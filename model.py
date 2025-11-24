import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertModel

class MultiScaleFeatureExtractor(nn.Module):
    """多尺度特征提取器"""
    
    def __init__(self, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super(MultiScaleFeatureExtractor, self).__init__()
        
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=1, padding=0)
        self.conv2 = nn.Conv1d(input_dim, 64, kernel_size=2, padding=1)
        self.conv3 = nn.Conv1d(input_dim, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(input_dim, 64, kernel_size=5, padding=2)
        self.conv5 = nn.Conv1d(input_dim, 64, kernel_size=7, padding=3)
        
        self.residual = nn.Sequential(
            nn.Conv1d(input_dim, 320, kernel_size=1),
            nn.BatchNorm1d(320)
        )
        
        self.fusion = nn.Sequential(
            nn.Linear(320, 512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(512),
            nn.Linear(512, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_input = x.transpose(1, 2)
        
        feat1 = F.relu(self.conv1(x_input))
        feat2 = F.relu(self.conv2(x_input))
        feat3 = F.relu(self.conv3(x_input))
        feat4 = F.relu(self.conv4(x_input))
        feat5 = F.relu(self.conv5(x_input))
        
        pool1 = F.adaptive_avg_pool1d(feat1, 1).squeeze(-1)
        pool2 = F.adaptive_avg_pool1d(feat2, 1).squeeze(-1)
        pool3 = F.adaptive_avg_pool1d(feat3, 1).squeeze(-1)
        pool4 = F.adaptive_avg_pool1d(feat4, 1).squeeze(-1)
        pool5 = F.adaptive_avg_pool1d(feat5, 1).squeeze(-1)
        
        multi_scale_features = torch.cat([pool1, pool2, pool3, pool4, pool5], dim=1)
        residual_features = F.adaptive_avg_pool1d(self.residual(x_input), 1).squeeze(-1)
        
        fused_features = self.fusion(multi_scale_features + residual_features)
        return fused_features

class PerspectiveFeatureExtractor(nn.Module):
    """视角特征提取器"""
    
    def __init__(self, perspective_type: str, input_dim: int = 768, output_dim: int = 256, dropout: float = 0.1):
        super(PerspectiveFeatureExtractor, self).__init__()
        self.perspective_type = perspective_type
        
        if perspective_type == "belief":
            self.feature_net = nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(512, 384),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(384, output_dim),
            )
            self.attention = nn.MultiheadAttention(output_dim, 4, dropout=dropout)
            
        elif perspective_type == "desire":
            self.feature_net = nn.Sequential(
                nn.Linear(input_dim, 448),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(448, output_dim),
            )
            self.channel_attention = nn.Sequential(
                nn.Linear(output_dim, output_dim // 4),
                nn.ReLU(),
                nn.Linear(output_dim // 4, output_dim),
                nn.Sigmoid()
            )
        else:  # plan
            self.feature_net = nn.Sequential(
                nn.Linear(input_dim, 320),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(320, output_dim),
            )
            self.residual = nn.Linear(input_dim, output_dim)
        
        self.layer_norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.perspective_type == "belief":
            features = self.feature_net(x)
            features_attn = features.unsqueeze(1)
            attended, _ = self.attention(features_attn, features_attn, features_attn)
            features = features + attended.squeeze(1)
            
        elif self.perspective_type == "desire":
            features = self.feature_net(x)
            attention_weights = self.channel_attention(features)
            features = features * attention_weights
            
        else:  # plan
            base_features = self.feature_net(x)
            residual_features = self.residual(x)
            features = base_features + residual_features
        
        features = self.layer_norm(features)
        return self.dropout(features)

class IntentClassifier(nn.Module):
    """意图分类器"""
    
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.2):
        super(IntentClassifier, self).__init__()
        
        self.psych_special_head = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1)
        )
        
        self.shared_net = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_intents - 1)
        )
        
        self.label_correlation = nn.Parameter(torch.eye(num_intents))
        self.attention = nn.MultiheadAttention(
            embed_dim=num_intents, 
            num_heads=2,
            dropout=dropout,
            batch_first=True
        )
        
        self.num_intents = num_intents
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        
        psych_logit = self.psych_special_head(x)
        other_logits = self.shared_net(x)
        
        intent_logits = torch.cat([other_logits[:, :1], psych_logit, other_logits[:, 1:]], dim=1)
        correlated_logits = torch.matmul(intent_logits, self.label_correlation)
        
        logits_reshaped = correlated_logits.unsqueeze(1)
        attended_logits, _ = self.attention(logits_reshaped, logits_reshaped, logits_reshaped)
        attended_logits = attended_logits.squeeze(1)
        
        final_logits = correlated_logits + 0.3 * attended_logits
        return final_logits

class FairnessClassifier(nn.Module):
    """公平性分类器"""
    
    def __init__(self, feature_dim: int = 256, dropout: float = 0.2):
        super(FairnessClassifier, self).__init__()
        
        self.fairness_net = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_reshaped = x.unsqueeze(1)
        attended_x, _ = self.attention(x_reshaped, x_reshaped, x_reshaped)
        attended_x = attended_x.squeeze(1)
        
        enhanced_features = x + 0.2 * attended_x
        fairness_logits = self.fairness_net(enhanced_features)
        return fairness_logits

class IntentAggregator(nn.Module):
    """意图聚合器"""
    
    def __init__(self, feature_dim: int = 256, num_intents: int = 4, dropout: float = 0.1):
        super(IntentAggregator, self).__init__()
        
        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 3),
            nn.Softmax(dim=1)
        )
        
        self.fusion_network = nn.Sequential(
            nn.Linear(feature_dim * 3, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(feature_dim * 2),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim)
        )
        
        self.intent_classifier = IntentClassifier(feature_dim, num_intents, dropout)
        
    def forward(self, belief_features: torch.Tensor, desire_features: torch.Tensor, 
                plan_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        
        concatenated = torch.cat([belief_features, desire_features, plan_features], dim=1)
        gate_weights = self.gate_network(concatenated)
        
        weighted_belief = belief_features * gate_weights[:, 0:1]
        weighted_desire = desire_features * gate_weights[:, 1:2]
        weighted_plan = plan_features * gate_weights[:, 2:3]
        
        weighted_concatenated = torch.cat([weighted_belief, weighted_desire, weighted_plan], dim=1)
        fused_features = self.fusion_network(weighted_concatenated)
        
        intent_logits = self.intent_classifier(fused_features)
        
        return {
            'intent_logits': intent_logits,
            'fused_features': fused_features,
            'gate_weights': gate_weights
        }

class FakeNewsDetectionModel(nn.Module):
    """虚假新闻检测模型"""
    
    def __init__(self, bert_model, hidden_size: int = 768, feature_dim: int = 256, dropout: float = 0.3):
        super(FakeNewsDetectionModel, self).__init__()
        
        self.bert = bert_model
        
        self.multi_scale_extractor = MultiScaleFeatureExtractor(hidden_size, feature_dim, dropout)
        self.belief_extractor = PerspectiveFeatureExtractor("belief", hidden_size, feature_dim, dropout)
        self.desire_extractor = PerspectiveFeatureExtractor("desire", hidden_size, feature_dim, dropout)
        self.plan_extractor = PerspectiveFeatureExtractor("plan", hidden_size, feature_dim, dropout)
        
        self.intent_aggregator = IntentAggregator(feature_dim, 4, dropout)
        
        self.stance_classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3)
        )
        
        self.harmfulness_classifier = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)
        )
        
        self.fairness_classifier = FairnessClassifier(feature_dim, dropout)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = bert_output.last_hidden_state
        cls_features = bert_output.pooler_output
        
        multi_scale_features = self.multi_scale_extractor(sequence_output)
        belief_features = self.belief_extractor(cls_features)
        desire_features = self.desire_extractor(cls_features)
        plan_features = self.plan_extractor(cls_features)
        
        belief_features = self.dropout(belief_features)
        desire_features = self.dropout(desire_features)
        plan_features = self.dropout(plan_features)
        multi_scale_features = self.dropout(multi_scale_features)
        
        intent_output = self.intent_aggregator(belief_features, desire_features, plan_features)
        fused_features = intent_output['fused_features']
        intent_logits = intent_output['intent_logits']
        
        stance_input = torch.cat([multi_scale_features, belief_features], dim=1)
        stance_logits = self.stance_classifier(stance_input)
        
        harmfulness_input = torch.cat([multi_scale_features, plan_features], dim=1)
        harmfulness_logits = self.harmfulness_classifier(harmfulness_input)
        
        fairness_logits = self.fairness_classifier(fused_features)
        
        return {
            'stance': stance_logits,
            'intent': intent_logits,
            'harmfulness': harmfulness_logits,
            'fairness': fairness_logits
        }