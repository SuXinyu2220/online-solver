import streamlit as st
import sympy as sp
import re

st.set_page_config(page_title="全能线性代数求解器", layout="wide")
st.title("🎓 全能线性方程组求解器")
st.info("支持三种输入模式：直接写方程、独立输入系数矩阵、直接输入增广矩阵")
st.markdown("---")

# --- 辅助函数：将文本矩阵转换为 SymPy 矩阵 ---
def parse_matrix_from_text(text):
    # 将换行符分割为行
    rows = text.strip().split('\n')
    matrix_data = []
    for row in rows:
        if not row.strip(): continue
        # 将逗号或空格分割为元素
        # 使用正则表达式处理连续空格或逗号
        elems = re.split(r'[,\s]+', row.strip())
        # 将每个元素转为 SymPy 对象（支持分数、根号等）
        matrix_data.append([sp.sympify(e) for e in elems])
    return sp.Matrix(matrix_data)

# --- 1. 输入模式选择 ---
input_mode = st.radio(
    "👉 请选择输入方式：",
    ("✍️ 输入线性方程组 (Equations)", 
     "🔲 输入系数矩阵 A 和常数向量 b", 
     "🧱 直接输入增广矩阵 (Augmented Matrix)"),
    horizontal=True
)

st.divider()

# 初始化核心变量
A = None
b = None
symbols = []
data_ready = False # 标记是否准备好开始计算

try:
    # --- 模式 A: 输入方程组 ---
    if "Equations" in input_mode:
        default_text = "x + y + z = 6\n2x - y + z = 3\nx + y - z = 0"
        input_text = st.text_area("每行输入一个方程：", value=default_text, height=150)
        
        if st.button("计算 (From Equations)"):
            raw_lines = [line for line in input_text.strip().split('\n') if line.strip()]
            if not raw_lines:
                st.error("请输入方程")
                st.stop()
            
            # 提取变量并解析
            all_symbols = set()
            parsed_eqs = []
            for line in raw_lines:
                if "=" in line:
                    lhs, rhs = line.split("=")
                    eq = sp.sympify(lhs) - sp.sympify(rhs)
                else:
                    eq = sp.sympify(line)
                parsed_eqs.append(eq)
                all_symbols.update(eq.free_symbols)
            
            symbols = sorted(list(all_symbols), key=lambda s: s.name)
            A, b = sp.linear_eq_to_matrix(parsed_eqs, symbols)
            data_ready = True

    # --- 模式 B: 输入 A 和 b ---
    elif "A 和常数向量 b" in input_mode:
        col1, col2 = st.columns([3, 1])
        with col1:
            txt_A = st.text_area("输入系数矩阵 A (每行数字用空格隔开):", "1 1 1\n2 -1 1\n1 1 -1", height=150)
        with col2:
            txt_b = st.text_area("输入常数向量 b:", "6\n3\n0", height=150)
            
        if st.button("计算 (From A & b)"):
            A = parse_matrix_from_text(txt_A)
            b = parse_matrix_from_text(txt_b)
            
            # 检查维度
            if A.rows != b.rows:
                st.error(f"维度不匹配！A 有 {A.rows} 行，但 b 有 {b.rows} 行。")
                st.stop()
            
            # 自动生成变量 x1, x2...
            symbols = [sp.symbols(f'x_{i+1}') for i in range(A.cols)]
            data_ready = True

    # --- 模式 C: 输入增广矩阵 ---
    elif "Augmented Matrix" in input_mode:
        st.caption("注意：矩阵的最后一列将被视为常数向量 b")
        txt_aug = st.text_area("输入增广矩阵 (最后一列是 b):", "1 1 1 6\n2 -1 1 3\n1 1 -1 0", height=150)
        
        if st.button("计算 (From Augmented)"):
            aug_input = parse_matrix_from_text(txt_aug)
            
            # 切片：前n-1列是A，最后一列是b
            A = aug_input[:, :-1]
            b = aug_input[:, -1]
            
            # 自动生成变量
            symbols = [sp.symbols(f'x_{i+1}') for i in range(A.cols)]
            data_ready = True

    # ============================================
    #       通用处理逻辑 (一旦 A, b, symbols 就绪)
    # ============================================
    if data_ready and A is not None and b is not None:
        
        # 1. 构造增广矩阵
        aug_matrix = A.row_join(b)
        
        # 2. 基础计算
        rank_A = A.rank()
        rank_Aug = aug_matrix.rank()
        n_unknowns = len(symbols)
        rref_matrix, pivot_columns = aug_matrix.rref()

        # --- 界面展示 ---
        st.markdown("### 📊 详细求解过程")
        
        c1, c2 = st.columns(2)
        
        with c1:
            st.info("1. 矩阵定义")
            st.write("**系数矩阵 A:**")
            st.latex(sp.latex(A))
            st.write("**常数向量 b:**")
            st.latex(sp.latex(b))
            st.write("**未知数向量 x:**")
            st.latex(sp.latex(sp.Matrix(symbols)))

        with c2:
            st.info("2. 增广矩阵与化简")
            st.write("**增广矩阵 $(A|b)$:**")
            st.latex(sp.latex(aug_matrix))
            st.write("⬇️ **行最简阶梯形 (RREF):**")
            st.latex(sp.latex(rref_matrix))

        st.markdown("---")
        st.info("3. 秩的判别分析 (Rouché–Capelli 定理)")

        st.markdown(f"""
        *   未 知 数 个 数 $n = {n_unknowns}$
        *   系数矩阵的秩 $R(A) = {rank_A}$
        *   增广矩阵的秩 $R(A|b) = {rank_Aug}$
        """)

        # --- 核心判别逻辑 ---
        if rank_A != rank_Aug:
            st.error("🚫 **无解 (No Solution)**")
            st.write(f"判据：$R(A) = {rank_A} \\neq R(A|b) = {rank_Aug}$，矛盾方程。")
            
        elif rank_A == rank_Aug:
            if rank_A == n_unknowns:
                st.success("✅ **唯一解 (Unique Solution)**")
                st.write(f"判据：$R(A) = R(A|b) = n = {rank_A}$，满秩。")
                
                # 求解
                sol = sp.solve_linear_system(aug_matrix, *symbols)
                st.markdown("#### 最终解：")
                # 格式化输出
                result_str = ", ".join([f"{k.name} = {sp.latex(v)}" for k, v in sol.items()])
                st.latex(result_str)

            elif rank_A < n_unknowns:
                free_num = n_unknowns - rank_A
                st.warning("♾️ **无穷多解 (Infinite Solutions)**")
                st.write(f"判据：$R(A) = R(A|b) = {rank_A} < n ({n_unknowns})$")
                st.write(f"自由变量个数：$n - R(A) = {free_num}$ 个")
                
                st.markdown("#### 通解：")
                gen_sol = sp.linsolve((A, b), symbols)
                sol_list = list(gen_sol)[0]
                for s, v in zip(symbols, sol_list):
                    st.latex(f"{s.name} = {sp.latex(v)}")

except Exception as e:
    st.error(f"解析数据时发生错误: {e}")
    st.write("请检查输入格式是否正确，例如是否包含了非法字符，或者矩阵行列数是否对齐。")

