import streamlit as st
import dspy
import pandas as pd
from typing import List, Dict, Tuple, Optional, Set
import difflib
from collections import defaultdict

# 页面配置
st.set_page_config(
    page_title="提示词优化工具",
    page_icon="🚀",
    layout="wide"
)

# 文本处理工具
def clean_text(text: str) -> str:
    """清理文本，处理空值和全角字符"""
    if not text or pd.isna(text):
        return ""
    full_width_punct = {'：': ':', '，': ',', '。': '.', '；': ';', '！': '!', '？': '?',
                        '“': '"', '”': '"', '‘': "'", '’': "'", '（': '(', '）': ')',
                        '【': '[', '】': ']', '《': '<', '》': '>', '—': '-', '…': '...', '　': ' '}
    for c, replacement in full_width_punct.items():
        text = text.replace(c, replacement)
    return text.strip()

# 模型初始化
@st.cache_resource
def init_lm(api_key: str, api_base: str, model_name: str):
    """初始化语言模型"""
    try:
        lm = dspy.LM(
            model=f"openai/{model_name}",
            api_base=api_base,
            api_key=api_key,
            model_type="chat",
            temperature=0.7,
            max_tokens=3000,
            enable_thinking=False,
            lm_kwargs={"enable_thinking": False}
        )
        dspy.configure(lm=lm)
        return lm
    except Exception as e:
        st.error(f"模型初始化失败: {str(e)}")
        return None

# --------------------------
# 计算精确率和召回率
# --------------------------
def calculate_metrics(predictions: List[str], labels: List[str]) -> Tuple[float, float, float]:
    """计算准确率、精确率和召回率"""
    if not predictions or not labels:
        return 0.0, 0.0, 0.0
    
    # 准确率
    accuracy = sum(p == l for p, l in zip(predictions, labels)) / len(predictions)
    
    # 计算所有唯一标签
    all_labels = list(set(labels))
    if not all_labels:
        return accuracy, 0.0, 0.0
    
    # 计算每个类别的精确率和召回率
    precision_scores = []
    recall_scores = []
    
    for label in all_labels:
        # 真正例 (TP): 预测为label且实际为label
        tp = sum(p == label and l == label for p, l in zip(predictions, labels))
        # 假正例 (FP): 预测为label但实际不是label
        fp = sum(p == label and l != label for p, l in zip(predictions, labels))
        # 假负例 (FN): 实际为label但预测不是label
        fn = sum(p != label and l == label for p, l in zip(predictions, labels))
        
        # 精确率: TP / (TP + FP)，避免除以零
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        # 召回率: TP / (TP + FN)，避免除以零
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        precision_scores.append(precision)
        recall_scores.append(recall)
    
    # 计算宏平均精确率和召回率
    macro_precision = sum(precision_scores) / len(precision_scores)
    macro_recall = sum(recall_scores) / len(recall_scores)
    
    return accuracy, macro_precision, macro_recall

# --------------------------
# 核心签名定义
# --------------------------
class PromptTemplateOptimizerSignature(dspy.Signature):
    """优化提示词模板，每轮必须有实质性变化"""
    original_template = dspy.InputField(desc="原始提示词模板（仅含判断规则）")
    error_cases = dspy.InputField(desc="错误案例：[文本片段:xxx, 原预测:xxx, 正确标签:xxx, 错误原因分析:xxx]")
    optimization_guidelines = dspy.InputField(desc="优化指南：如何修改模板以减少错误")
    optimized_template = dspy.OutputField(desc="优化后的模板（必须有实质性变化，保持清晰结构）")

class TemplateBasedLabelerSignature(dspy.Signature):
    """使用提示词模板对文本进行标注"""
    prompt_template = dspy.InputField(desc="包含判断规则的提示词模板")
    text = dspy.InputField(desc="需要标注的文本内容")
    label = dspy.OutputField(desc="根据模板判断的结果")

# --------------------------
# 提示词生成与优化签名
# --------------------------
class PromptGeneratorSignature(dspy.Signature):
    """根据需求生成高质量提示词"""
    task_description = dspy.InputField(desc="任务描述：需要完成的具体任务")
    generation_guidelines = dspy.InputField(desc="生成指南：提示词的风格、长度、重点等要求")
    generated_prompt = dspy.OutputField(desc="生成的提示词，需符合指南要求且实用性强")

class StandalonePromptOptimizerSignature(dspy.Signature):
    """独立优化提示词，不依赖错误案例"""
    original_prompt = dspy.InputField(desc="需要优化的原始提示词")
    optimization_direction = dspy.InputField(desc="优化方向：需要改进的方面和具体要求")
    optimized_prompt = dspy.OutputField(desc="优化后的提示词，需有实质性改进")

# --------------------------
# 核心模块
# --------------------------
class PromptTemplateOptimizer(dspy.Module):
    """提示词模板优化器，确保每轮有实质性变化"""
    def __init__(self):
        super().__init__()
        self.optimize = dspy.ChainOfThought(PromptTemplateOptimizerSignature)
    
    def forward(self, original_template: str, error_cases: List[Dict], task_type: str, previous_feedback: str = "") -> str:
        """优化提示词模板"""
        # 格式化错误案例
        formatted_errors = []
        for i, case in enumerate(error_cases[:5]):
            formatted_errors.append(
                f"案例{i+1}:\n"
                f"- 文本: {case['text'][:100]}...\n"
                f"- 预测结果: {case['pred']}\n"
                f"- 正确结果: {case['true']}\n"
                f"- 错误原因: {case['error_reason']}\n"
            )
        formatted_errors_text = "\n".join(formatted_errors)
        
        # 优化指南
        optimization_guidelines = f"""
        1. 你正在优化一个用于{task_type}的提示词模板。
        2. 必须对原始模板进行实质性修改，不能仅做微小调整或格式变化。
        3. 修改应针对错误案例中发现的问题，增加或修正判断规则。
        4. 新增规则请用【新增】标记，修正规则请用【修正】标记。
        5. 保持模板结构清晰，便于理解和应用。
        6. 不要包含任何具体示例文本，只保留判断规则。
        7. 历史反馈：{previous_feedback if previous_feedback else '无'}
        """
        
        # 生成初步优化模板
        result = self.optimize(
            original_template=original_template,
            error_cases=formatted_errors_text,
            optimization_guidelines=optimization_guidelines
        )
        
        optimized_template = clean_text(result.optimized_template)
        
        # 检查模板是否有实质性变化，若没有则强制重新生成
        if self._is_minor_change(original_template, optimized_template):
            optimization_guidelines += "\n⚠️ 重要警告：上一次优化未对模板进行实质性修改，请务必添加或修改规则！"
            result = self.optimize(
                original_template=original_template,
                error_cases=formatted_errors_text,
                optimization_guidelines=optimization_guidelines
            )
            optimized_template = clean_text(result.optimized_template)
        
        return optimized_template
    
    def _is_minor_change(self, original: str, optimized: str) -> bool:
        """判断模板变化是否为微小变化"""
        def normalize(text: str) -> str:
            return " ".join(text.replace("\n", " ").split()).lower()
        
        original_norm = normalize(original)
        optimized_norm = normalize(optimized)
        
        if original_norm == optimized_norm:
            return True
        
        similarity = difflib.SequenceMatcher(None, original_norm, optimized_norm).ratio()
        return similarity > 0.95

class TemplateLabeler(dspy.Module):
    """基于提示词模板的标注器"""
    def __init__(self, prompt_template: str):
        super().__init__()
        self.prompt_template = prompt_template
        self.label = dspy.ChainOfThought(TemplateBasedLabelerSignature)
    
    def forward(self, text: str) -> str:
        """使用模板对文本进行标注"""
        result = self.label(
            prompt_template=self.prompt_template,
            text=text
        )
        return clean_text(result.label)

# --------------------------
# 提示词生成与优化模块
# --------------------------
class PromptGenerator(dspy.Module):
    """提示词生成器"""
    def __init__(self):
        super().__init__()
        self.generate = dspy.ChainOfThought(PromptGeneratorSignature)
    
    def forward(self, task_description: str, generation_guidelines: str) -> str:
        """生成提示词"""
        result = self.generate(
            task_description=task_description,
            generation_guidelines=generation_guidelines
        )
        return clean_text(result.generated_prompt)

class StandalonePromptOptimizer(dspy.Module):
    """独立的提示词优化器"""
    def __init__(self):
        super().__init__()
        self.optimize = dspy.ChainOfThought(StandalonePromptOptimizerSignature)
    
    def forward(self, original_prompt: str, optimization_direction: str) -> str:
        """优化提示词"""
        result = self.optimize(
            original_prompt=original_prompt,
            optimization_direction=optimization_direction
        )
        optimized = clean_text(result.optimized_prompt)
        
        # 检查是否有实质性变化
        if self._is_minor_change(original_prompt, optimized):
            optimization_direction += "\n⚠️ 重要警告：上一次优化未进行实质性修改，请务必做出明显改进！"
            result = self.optimize(
                original_prompt=original_prompt,
                optimization_direction=optimization_direction
            )
            optimized = clean_text(result.optimized_prompt)
        
        return optimized
    
    def _is_minor_change(self, original: str, optimized: str) -> bool:
        """判断变化是否为微小变化"""
        def normalize(text: str) -> str:
            return " ".join(text.replace("\n", " ").split()).lower()
        
        original_norm = normalize(original)
        optimized_norm = normalize(optimized)
        
        if original_norm == optimized_norm:
            return True
        
        similarity = difflib.SequenceMatcher(None, original_norm, optimized_norm).ratio()
        return similarity > 0.9

# --------------------------
# 优化流水线（无回滚机制）
# --------------------------
class TemplateOptimizationPipeline(dspy.Module):
    def __init__(self, original_template: str, task_type: str):
        super().__init__()
        self.original_template = original_template
        self.task_type = task_type
        self.optimizer = PromptTemplateOptimizer()
        self.optimization_history = []
        self.best_accuracy = 0.0
        self.best_precision = 0.0
        self.best_recall = 0.0
        self.best_template = original_template
        self.current_template = original_template
    
    def evaluate_template(self, template: str, examples: List[dspy.Example]) -> Tuple[float, float, float, List[Dict], int]:
        """评估模板性能，返回准确率、精确率、召回率、错误案例和有效样本数"""
        labeler = TemplateLabeler(template)
        predictions = []
        true_labels = []
        error_cases = []
        valid_count = 0
        
        for example in examples:
            text = clean_text(example.text)
            true_label = clean_text(str(example.label))
            
            if not text or not true_label:
                continue
                
            valid_count += 1
            pred = labeler(text)
            predictions.append(pred)
            true_labels.append(true_label)
            
            if pred != true_label:
                error_reason = self._analyze_error(template, text, pred, true_label)
                error_cases.append({
                    "text": text,
                    "pred": pred,
                    "true": true_label,
                    "error_reason": error_reason
                })
        
        # 计算指标
        accuracy, precision, recall = calculate_metrics(predictions, true_labels)
        return accuracy, precision, recall, error_cases, valid_count
    
    def _analyze_error(self, template: str, text: str, pred: str, true_label: str) -> str:
        """通用错误原因分析"""
        if pred not in template and true_label not in template:
            return "模板可能缺少相关判断规则"
        elif pred in template and true_label not in template:
            return "模板可能对正确标签的判断规则不明确"
        elif pred not in template and true_label in template:
            return "模板可能对预测标签的判断规则定义过宽"
        else:
            return "模型应用模板规则时出现偏差"
    
    def optimize(self, examples: List[dspy.Example], target_accuracy: float = 0.9, 
                 max_rounds: int = 5, progress_callback=None) -> Tuple[float, float, float, str, List[Dict]]:
        """无回滚机制的优化流程，始终基于最新模板继续优化"""
        self.optimization_history = []
        self.best_accuracy = 0.0
        self.best_precision = 0.0
        self.best_recall = 0.0
        self.best_template = self.original_template
        self.current_template = self.original_template
        
        # 第0轮：仅评估原始模板
        init_accuracy, init_precision, init_recall, init_errors, valid_count = self.evaluate_template(self.original_template, examples)
        self.best_accuracy = init_accuracy
        self.best_precision = init_precision
        self.best_recall = init_recall
        self.best_template = self.original_template
        
        self.optimization_history.append({
            "round": 0,
            "template": self.original_template,
            "accuracy": init_accuracy,
            "precision": init_precision,
            "recall": init_recall,
            "error_count": len(init_errors),
            "valid_count": valid_count,
            "change": "初始模板（未优化）",
            "status": "评估完成"
        })
        
        if progress_callback:
            progress_callback(0, f"第0轮：初始评估完成，正确率{init_accuracy:.2%}，精确率{init_precision:.2%}，召回率{init_recall:.2%}，错误{len(init_errors)}个")
        
        # 从第1轮开始优化（无回滚，始终前进）
        for round_num in range(1, max_rounds + 1):
            # 1. 获取当前模板的错误案例
            current_accuracy, current_precision, current_recall, current_errors, _ = self.evaluate_template(self.current_template, examples)
            
            if not current_errors:
                # 无错误案例，提前结束
                status_msg = f"第{round_num}轮：无错误案例，优化完成"
                if progress_callback:
                    progress_callback(1.0, status_msg)
                self.optimization_history.append({
                    "round": round_num,
                    "template": self.current_template,
                    "accuracy": current_accuracy,
                    "precision": current_precision,
                    "recall": current_recall,
                    "error_count": 0,
                    "valid_count": valid_count,
                    "change": "无错误案例，停止优化",
                    "status": "优化完成"
                })
                break
            
            # 2. 准备历史反馈（告知模型上一轮表现）
            previous_feedback = ""
            if round_num > 1:
                prev_round = self.optimization_history[-1]
                accuracy_change = current_accuracy - prev_round["accuracy"]
                change_desc = "提升" if accuracy_change > 0 else "下降" if accuracy_change < 0 else "持平"
                previous_feedback = f"上一轮正确率{prev_round['accuracy']:.2%}，与前一轮相比{change_desc}{abs(accuracy_change):.2%}。"
            
            # 3. 优化模板（无论上一轮表现如何，都继续优化）
            with st.spinner(f"第{round_num}轮：正在优化模板..."):
                new_template = self.optimizer(
                    original_template=self.current_template,
                    error_cases=current_errors,
                    task_type=self.task_type,
                    previous_feedback=previous_feedback
                )
            
            # 4. 评估新模板
            new_accuracy, new_precision, new_recall, new_errors, _ = self.evaluate_template(new_template, examples)
            
            # 5. 更新当前模板（始终使用新模板继续优化）
            self.current_template = new_template
            
            # 6. 更新最佳模板记录
            if new_accuracy > self.best_accuracy:
                self.best_accuracy = new_accuracy
                self.best_precision = new_precision
                self.best_recall = new_recall
                self.best_template = new_template
                status = "优化，正确率提升"
            elif new_accuracy == self.best_accuracy:
                status = "优化，正确率持平"
            else:
                status = "优化，正确率下降"
            
            # 7. 提取模板变化
            change_desc = self._extract_changes(self.optimization_history[-1]["template"], new_template)
            
            # 8. 记录历史
            self.optimization_history.append({
                "round": round_num,
                "template": new_template,
                "accuracy": new_accuracy,
                "precision": new_precision,
                "recall": new_recall,
                "error_count": len(new_errors),
                "valid_count": valid_count,
                "change": change_desc,
                "status": status
            })
            
            # 9. 进度反馈
            if progress_callback:
                progress = round_num / max_rounds
                progress_callback(progress, 
                                 f"第{round_num}轮：正确率{new_accuracy:.2%}，精确率{new_precision:.2%}，召回率{new_recall:.2%}，错误{len(new_errors)}个，状态：{status}")
            
            # 10. 检查是否达到目标
            if new_accuracy >= target_accuracy:
                if progress_callback:
                    progress_callback(1.0, f"第{round_num}轮：已达到目标正确率{target_accuracy:.2%}")
                break
        
        # 最终反馈
        if self.best_accuracy < target_accuracy and progress_callback:
            progress_callback(1.0, f"完成所有{max_rounds}轮优化，最佳正确率{self.best_accuracy:.2%}（未达目标）")
        
        return self.best_accuracy, self.best_precision, self.best_recall, self.best_template, self.optimization_history
    
    def _extract_changes(self, original: str, optimized: str) -> str:
        """提取模板变化描述"""
        optimized_lines = [line.strip() for line in optimized.split("\n") if line.strip()]
        changes = [line for line in optimized_lines if line.startswith("【新增】") or line.startswith("【修正】")]
        
        if changes:
            return "；".join([line[:80] for line in changes[:3]])
        
        original_len = len(original.split())
        optimized_len = len(optimized.split())
        
        if optimized_len > original_len:
            return f"新增内容（约{optimized_len - original_len}个词）"
        elif optimized_len < original_len:
            return f"精简内容（约减少{original_len - optimized_len}个词）"
        else:
            return "修改了部分内容"

# --------------------------
# 主界面
# --------------------------
def main():
    st.title("🚀 无回滚机制的提示词优化工具")
    st.markdown("持续优化提示词模板，无论正确率是否下降都继续迭代，确保每轮都有新变化")
    
    # 初始化会话状态
    init_states = {
        'lm': None, 'data': None, 'column_mapping': {}, 'pipeline': None,
        'optimization_results': [], 'original_template': "", 'task_type': "",
        'target_accuracy': 0.9, 'max_rounds': 5,
        # 提示词生成与优化相关状态
        'generated_prompt': "", 'optimized_standalone_prompt': ""
    }
    for key, val in init_states.items():
        if key not in st.session_state:
            st.session_state[key] = val
    
    # 左侧配置面板
    with st.sidebar:
        st.subheader("1. 模型配置")
        API_BASE = st.text_input("API基础路径", value="https://dashscope.aliyuncs.com/compatible-mode/v1")
        API_KEY = st.text_input("API密钥", type="password")
        model_name = st.text_input("模型名称", value="qwen3-14b")
        
        if st.button("初始化模型"):
            with st.spinner("正在初始化模型..."):
                st.session_state.lm = init_lm(API_KEY, API_BASE, model_name)
                if st.session_state.lm:
                    st.success("模型初始化成功！")
        
        # 优化参数设置
        if st.session_state.lm:
            st.subheader("2. 优化参数")
            st.session_state.target_accuracy = st.slider(
                "目标正确率(%)", 50, 100, 90, 5
            ) / 100
            
            st.session_state.max_rounds = st.slider(
                "最大优化轮次", 1, 10, 5
            )
    
    # 检查模型是否初始化
    if not st.session_state.lm:
        st.info("请先在左侧面板配置API信息并初始化模型")
        return
    
    # 主功能区标签页 - 调整顺序，将提示词生成与优化放在第一个
    tab1, tab2, tab3, tab4 = st.tabs(["1. 提示词生成与优化", "2. 数据上传", "3. 模板与任务设置", "4. 优化与结果"])
    
    # 1. 提示词生成与优化标签页（移至首位）
    with tab1:
        st.header("提示词生成与优化")
        st.markdown("独立的提示词生成和优化功能，无需标注数据即可使用")
        
        # 提示词生成功能
        st.subheader("🔤 提示词生成")
        task_description = st.text_area(
            "任务描述",
            placeholder="请详细描述需要通过提示词完成的任务，例如：生成一份电子邮件，用于向客户介绍新产品功能...",
            height=150,
            key="task_description"
        )
        
        generation_guidelines = st.text_area(
            "生成指南",
            placeholder="请描述提示词的风格、长度、重点等要求，例如：简洁明了，不超过200字，重点突出操作步骤...",
            height=100,
            key="generation_guidelines"
        )
        
        if st.button("生成提示词"):
            if not task_description.strip():
                st.error("请填写任务描述")
            elif not generation_guidelines.strip():
                st.error("请填写生成指南")
            else:
                with st.spinner("正在生成提示词..."):
                    generator = PromptGenerator()
                    generated = generator(
                        task_description=task_description,
                        generation_guidelines=generation_guidelines
                    )
                    st.session_state.generated_prompt = generated
                    st.success("提示词生成完成！")
        
        if st.session_state.generated_prompt:
            st.text_area(
                "生成的提示词",
                value=st.session_state.generated_prompt,
                height=300,
                key="generated_prompt_display"
            )
        
        # 分割线
        st.divider()
        
        # 提示词优化功能
        st.subheader("✨ 提示词优化")
        original_prompt = st.text_area(
            "原始提示词",
            value=st.session_state.generated_prompt,  # 可直接使用上方生成的提示词
            placeholder="请输入需要优化的提示词...",
            height=200,
            key="original_standalone_prompt"
        )
        
        optimization_direction = st.text_area(
            "优化方向",
            placeholder="请描述需要优化的方面和具体要求，例如：增强指令的明确性，增加对输出格式的要求，使结果更简洁...",
            height=100,
            key="optimization_direction"
        )
        
        if st.button("优化提示词"):
            if not original_prompt.strip():
                st.error("请输入原始提示词")
            elif not optimization_direction.strip():
                st.error("请填写优化方向")
            else:
                with st.spinner("正在优化提示词..."):
                    optimizer = StandalonePromptOptimizer()
                    optimized = optimizer(
                        original_prompt=original_prompt,
                        optimization_direction=optimization_direction
                    )
                    st.session_state.optimized_standalone_prompt = optimized
                    st.success("提示词优化完成！")
        
        if st.session_state.optimized_standalone_prompt:
            st.text_area(
                "优化后的提示词",
                value=st.session_state.optimized_standalone_prompt,
                height=300,
                key="optimized_prompt_display"
            )
    
    # 2. 数据上传标签页（原第一个标签页内容）
    with tab2:
        st.header("数据上传")
        st.markdown("上传包含文本和对应标签的数据（CSV或Excel格式）")
        
        uploaded_file = st.file_uploader("选择文件", type=["csv", "xlsx"])
        
        if uploaded_file:
            try:
                # 读取数据
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.session_state.data = df
                st.success(f"数据上传成功，共 {len(df)} 条记录")
                
                # 显示数据预览
                with st.expander("查看数据预览", expanded=True):
                    st.dataframe(df.head(5))
                
                # 列映射配置
                st.subheader("列映射")
                columns = df.columns.tolist()
                
                text_col = st.selectbox(
                    "选择文本列（需要标注的内容）",
                    [""] + columns,
                    key="text_column"
                )
                
                label_col = st.selectbox(
                    "选择标签列（正确的标注结果）",
                    [""] + columns,
                    key="label_column"
                )
                
                if text_col and label_col and text_col != label_col:
                    st.session_state.column_mapping = {
                        "text": text_col,
                        "label": label_col
                    }
                    st.success("列映射配置完成！")
                    
                    # 显示标签分布
                    label_distribution = df[label_col].apply(clean_text).value_counts()
                    with st.expander("查看标签分布", expanded=False):
                        st.bar_chart(label_distribution)
            
            except Exception as e:
                st.error(f"数据处理错误: {str(e)}")
    
    # 3. 模板与任务设置标签页（原第二个标签页内容）
    with tab3:
        st.header("模板与任务设置")
        
        # 检查数据是否准备就绪
        if not st.session_state.column_mapping or st.session_state.data is None:
            st.warning("请先在「2. 数据上传」标签页完成数据上传和列映射")
            return
        
        # 任务类型描述
        st.subheader("任务类型描述")
        st.session_state.task_type = st.text_input(
            "请描述标注任务类型（例如：情感分析、实体识别、意图分类等）",
            value=st.session_state.task_type,
            placeholder="例如：对用户反馈进行情感分析，判断其情绪是积极、中性还是消极"
        )
        
        # 原始提示词模板
        st.subheader("原始提示词模板")
        st.markdown("请输入用于标注的原始提示词模板，应包含明确的判断规则")
        
        # 模板示例
        sample_template = """
目标：对输入文本进行情感分析，判断文本表达的情感是积极、中性还是消极。

判断规则：
1. 积极：文本中包含正面评价、赞美、喜悦等情感词汇（如：满意、好、棒、开心等）
2. 中性：文本仅陈述事实，不包含明显的情感倾向
3. 消极：文本中包含负面评价、抱怨、不满等情感词汇（如：差、糟糕、生气、失望等）

输出要求：仅返回"积极"、"中性"或"消极"，不添加任何额外解释。
        """
        
        # 模板输入框
        st.session_state.original_template = st.text_area(
            "提示词模板",
            value=st.session_state.original_template or sample_template,
            height=300,
            key="template_input"
        )
        
        # 模板示例参考
        with st.expander("查看模板示例", expanded=False):
            st.text_area(
                "模板格式示例",
                value=sample_template,
                height=250,
                disabled=True,
                key="template_example"
            )
        
        # 初始化优化流水线
        if st.button("初始化优化流水线"):
            if not st.session_state.task_type.strip():
                st.error("请填写任务类型描述")
                return
                
            if not clean_text(st.session_state.original_template):
                st.error("提示词模板不能为空")
                return
                
            st.session_state.pipeline = TemplateOptimizationPipeline(
                original_template=st.session_state.original_template,
                task_type=st.session_state.task_type
            )
            st.success("优化流水线初始化成功！请前往「4. 优化与结果」标签页开始优化")
    
    # 4. 优化与结果标签页（原第三个标签页内容）
    with tab4:
        st.header("优化过程与结果")
        
        # 检查是否准备就绪
        if (not st.session_state.column_mapping or 
            st.session_state.data is None or 
            st.session_state.pipeline is None):
            st.warning("请先完成数据上传和模板设置，并初始化优化流水线")
            return
        
        # 准备示例数据
        df = st.session_state.data
        mapping = st.session_state.column_mapping
        
        # 过滤并准备有效示例
        examples = []
        for _, row in df.iterrows():
            text = clean_text(str(row[mapping["text"]]))
            label = clean_text(str(row[mapping["label"]]))
            
            if text and label:  # 仅保留有效数据
                examples.append(
                    dspy.Example(
                        text=text,
                        label=label
                    ).with_inputs("text")
                )
        
        # 显示数据统计
        st.subheader("数据统计")
        st.info(f"有效标注样本数：{len(examples)}")
        
        if len(examples) < 3:
            st.warning("有效样本数量过少（少于3条），可能影响优化效果")
            return
        
        # 开始优化按钮
        if st.button("开始优化流程"):
            # 初始化进度显示组件
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # 优化历史展示区域
            history_expander = st.expander("优化历史详情", expanded=True)
            history_container = history_expander.container()
            
            # 每轮优化详情展示区域
            round_details = st.expander("当前轮次详情", expanded=True)
            details_container = round_details.container()
            
            # 进度回调函数（确保key唯一）
            def update_progress(progress: float, message: str):
                progress_bar.progress(progress)
                status_text.text(f"状态：{message}")
                
                # 更新历史表格
                with history_container:
                    if st.session_state.pipeline.optimization_history:
                        history_df = pd.DataFrame([
                            {
                                "轮次": h["round"],
                                "正确率": f"{h['accuracy']:.2%}",
                                "精确率": f"{h['precision']:.2%}",
                                "召回率": f"{h['recall']:.2%}",
                                "错误数": h["error_count"],
                                "有效样本": h["valid_count"],
                                "状态": h["status"],
                                "主要变化": h["change"]
                            }
                            for h in st.session_state.pipeline.optimization_history
                        ])
                        st.dataframe(history_df, hide_index=True)
                
                # 更新当前轮次详情（使用时间戳确保key唯一）
                with details_container:
                    if st.session_state.pipeline.optimization_history:
                        import time
                        timestamp = int(time.time() * 1000)  # 毫秒级时间戳
                        latest = st.session_state.pipeline.optimization_history[-1]
                        st.write(f"### 第{latest['round']}轮详情")
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("正确率", f"{latest['accuracy']:.2%}")
                        with col2:
                            st.metric("精确率", f"{latest['precision']:.2%}")
                        with col3:
                            st.metric("召回率", f"{latest['recall']:.2%}")
                        with col4:
                            st.metric("错误数", latest["error_count"])
                        
                        st.subheader("当前提示词模板")
                        # 使用轮次+时间戳确保key绝对唯一
                        st.text_area(
                            label="完整模板",
                            value=latest["template"],
                            height=300,
                            key=f"template_round_{latest['round']}_{timestamp}",
                            disabled=True
                        )
            
            # 执行优化
            with st.spinner("优化流程启动中..."):
                best_accuracy, best_precision, best_recall, best_template, history = st.session_state.pipeline.optimize(
                    examples=examples,
                    target_accuracy=st.session_state.target_accuracy,
                    max_rounds=st.session_state.max_rounds,
                    progress_callback=update_progress
                )
                
                # 保存优化结果
                st.session_state.optimization_results.append({
                    "timestamp": pd.Timestamp.now(),
                    "best_accuracy": best_accuracy,
                    "best_precision": best_precision,
                    "best_recall": best_recall,
                    "best_template": best_template,
                    "history": history,
                    "rounds_completed": len(history) - 1
                })
            
            # 显示最终结果
            st.subheader("### 优化完成！最终结果")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("最佳正确率", f"{best_accuracy:.2%}")
            with col2:
                st.metric("最佳精确率", f"{best_precision:.2%}")
            with col3:
                st.metric("最佳召回率", f"{best_recall:.2%}")
            with col4:
                st.metric("完成轮次", len(history) - 1)
            
            # 显示最佳模板
            st.subheader("最佳提示词模板")
            st.text_area(
                label="优化过程中表现最好的模板",
                value=best_template,
                height=400,
                key="final_best_template"
            )
        
        # 显示历史优化结果
        if st.session_state.optimization_results:
            st.subheader("历史优化记录")
            for i, result in enumerate(reversed(st.session_state.optimization_results)):
                with st.expander(f"记录 {i+1} - {result['timestamp'].strftime('%Y-%m-%d %H:%M')}", expanded=False):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("最佳正确率", f"{result['best_accuracy']:.2%}")
                    with col2:
                        st.metric("最佳精确率", f"{result['best_precision']:.2%}")
                    with col3:
                        st.metric("最佳召回率", f"{result['best_recall']:.2%}")
                    
                    st.subheader("最佳模板")
                    st.text_area(
                        label=f"历史最佳模板 {i+1}",
                        value=result["best_template"],
                        height=300,
                        disabled=True,
                        key=f"history_best_template_{i}"
                    )

if __name__ == "__main__":
    main()
