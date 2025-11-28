import streamlit as st
import sympy as sp
from sympy import Matrix

# 设置网页标题和布局
st.set_page_config(page_title="线性方程组求解器 Web版", layout="centered")

# --- 核心逻辑 (保留了原有的逻辑，稍作修改以适应Web) ---

def parse_equation(equation_str, variables):
    var_dict = {str(v): v for v in variables}
    if "=" in equation_str:
        left, right = equation_str.split('=')
    else:
        left, right = equation_str, "0"
        
    expr = sp.expand(sp.sympify(left, locals=var_dict, rational=True) - sp.sympify(right, locals=var_dict, rational=True))
    coeffs = [sp.Rational(expr.coeff(v)) for v in variables]
    constant = sp.Rational(-expr.as_coefficients_dict().get(1, 0))
    return coeffs, constant

def process_equations_input(input_text):
    equations_list = [line.strip() for line in input_text.splitlines() if line.strip()]
    if not equations_list:
        raise ValueError("请输入方程！")

    all_symbols = set()
    for eq in equations_list:
        check_str = eq.replace("=", "-(") + ")" if "=" in eq else eq
        all_symbols |= set(sp.sympify(check_str, rational=True).free_symbols)
    
    vars_sym = sorted(list(all_symbols), key=lambda s: str(s))
    if not vars_sym:
        raise ValueError("未检测到变量。")

    A_rows, b_vals = [], []
    for eq in equations_list:
        coeffs, const = parse_equation(eq, vars_sym)
        A_rows.append(coeffs)
        b_vals.append(const)
        
    return Matrix(A_rows), Matrix(b_vals), vars_sym

def process_matrix_input(input_text):
    rows = [line.strip() for line in input_text.splitlines() if line.strip()]
    if not rows:
        raise ValueError("请输入矩阵数据！")
    
    matrix_data = []
    for line in rows:
        # 兼容中文逗号等
        parts = line.replace('，', ' ').replace(',', ' ').split()
        try:
            row_nums = [sp.Rational(p) for p in parts]
        except:
            raise ValueError(f"矩阵包含无法识别的数字：{line}")
        matrix_data.append(row_nums)
    
    Aug_Matrix = Matrix(matrix_data)
    _, cols_count = Aug_Matrix.shape
    if cols_count < 2:
        raise ValueError("矩阵列数太少，无法构成增广矩阵！")

    A = Aug_Matrix[:, :-1]
    b = Aug_Matrix[:, -1]
    num_vars = cols_count - 1
    vars_sym = [sp.symbols(f'x{i+1}') for i in range(num_vars)]
    return A, b, vars_sym

# --- Web 界面构建 ---

st.title("🧮 精确线性方程组求解器 (Web版)")
st.markdown("此工具使用 **SymPy** 进行符号计算，结果为精确分数而非小数。")

# 侧边栏或顶部的模式选择
input_mode = st.radio("选择输入模式：", ("线性方程组", "增广矩阵"), horizontal=True)

# 根据模式设置提示语和默认值
if input_mode == "线性方程组":
    helper_text = "格式提示：每行一个方程，支持 * 乘号。例如：2*x + 3*y = 5"
    default_val = "x + y = 5\n2*x - y = 1"
else:
    helper_text = "格式提示：纯数字矩阵，空格隔开，最后一位是常数。例如：1 1 5"
    default_val = "1 1 5\n2 -1 1"

# 输入框
st.info(helper_text)
input_text = st.text_area("在此输入数据：", value=default_val, height=150)

# 计算按钮
if st.button("开始计算", type="primary"):
    if not input_text.strip():
        st.warning("输入不能为空！")
    else:
        try:
            # 1. 处理输入
            if input_mode == "线性方程组":
                A, b, vars_sym = process_equations_input(input_text)
            else:
                A, b, vars_sym = process_matrix_input(input_text)
            
            Aug = A.row_join(b) # 构造增广矩阵
            
            # 2. 基础信息展示
            st.divider()
            st.subheader("1. 矩阵分析")
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**系数矩阵 A：**")
                st.latex(sp.latex(A))
            with col2:
                st.markdown("**增广矩阵 [A|b]：**")
                st.latex(sp.latex(Aug))

            # 3. 计算秩
            rank_A = A.rank()
            rank_Aug = Aug.rank()
            n = A.shape[1]

            st.write(f"系数矩阵秩 $R(A) = {rank_A}$，增广矩阵秩 $R(A|b) = {rank_Aug}$，未知数个数 $n = {n}$")

            # 4. 求解结论
            st.subheader("2. 求解结果")
            
            if rank_A != rank_Aug:
                st.error("【结论】无解 (No Solution)")
            elif rank_A == n:
                st.success("【结论】有唯一解 (Unique Solution)")
                sol_set = sp.linsolve((A, b), vars_sym)
                if sol_set:
                    solution = list(sol_set)[0]
                    # 美观显示解
                    latex_sol = []
                    for var, val in zip(vars_sym, solution):
                        latex_sol.append(f"{sp.latex(var)} = {sp.latex(val)}")
                    st.latex(r", \quad ".join(latex_sol))
            else:
                st.warning("【结论】有无穷多解 (Infinite Solutions)")
                sol_set = sp.linsolve((A, b), vars_sym)
                # SymPy 的无穷解通常包含参数，直接显示 LaTeX
                for sol in sol_set:
                    latex_sol = []
                    for var, val in zip(vars_sym, sol):
                        latex_sol.append(f"{sp.latex(var)} = {sp.latex(val)}")
                    st.latex(r", \quad ".join(latex_sol))

        except Exception as e:
            st.error(f"计算发生错误：{e}")
