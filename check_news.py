#!/usr/bin/env python3
"""
新闻虚假检测主程序
交互式检测单条新闻
"""

import sys
import os

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from detector import NewsDetector
from utils import print_colored_result

def main():
    """主函数"""
    # 模型路径配置
    model_path = "outputs/best_enhanced_dmint_model.pth"
    bert_path = "models/chinese-roberta-wwm-ext"
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"❌ 错误: 模型文件不存在: {model_path}")
        print("请确保模型文件在正确的位置")
        return
    
    if not os.path.exists(bert_path):
        print(f"❌ 错误: BERT模型不存在: {bert_path}")
        print("请确保BERT模型已下载")
        return
    
    print("正在初始化新闻检测器...")
    try:
        detector = NewsDetector(model_path, bert_path)
        print("✅ 检测器初始化成功！")
    except Exception as e:
        print(f"❌ 初始化检测器时出错: {e}")
        return
    
    print("\n" + "="*60)
    print("          新闻虚假检测系统")
    print("="*60)
    print("使用方法：")
    print("  1. 输入新闻内容后按回车键检测")
    print("  2. 输入 'quit' 或 '退出' 结束程序")
    print("  3. 输入 'help' 查看帮助")
    print("-"*60)
    
    while True:
        print("\n请输入新闻内容:")
        news_text = input("> ").strip()
        
        if news_text.lower() in ['quit', '退出', 'exit']:
            print("感谢使用，再见！")
            break
        elif news_text.lower() in ['help', '帮助']:
            print("\n帮助信息:")
            print("  - 输入新闻内容即可检测其真实性")
            print("  - 系统会分析新闻的立场、意图、公平性和有害性")
            print("  - 红色警告表示疑似虚假新闻")
            print("  - 绿色表示内容较为可信")
            continue
        elif not news_text:
            print("请输入有效的新闻内容")
            continue
        
        print("\n🔍 正在分析新闻...")
        print("-" * 60)
        
        try:
            # 进行检测
            result = detector.predict(news_text)
            
            # 显示结果
            print_colored_result(result)
            
            # 显示详细分析
            detailed_analysis = detector.get_detailed_analysis(result)
            print("\n详细分析报告:")
            print("=" * 50)
            print(detailed_analysis)
            
        except Exception as e:
            print(f"❌ 检测过程中出错: {e}")
            print("请尝试重新输入新闻内容")

if __name__ == "__main__":
    main()