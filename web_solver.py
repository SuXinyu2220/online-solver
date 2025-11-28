import streamlit as st
import sympy as sp

# 设置网页标题
st.set_page_config(page_title="线性代数过程求解器", layout="wide")
st.title("🎓 线性方程组：全过程详解")
st.markdown("---")

# --- 1. 输入区域 ---
st.sidebar.header("在此处输入方程")
st.sidebar.info("提示：支持 x, y, z, x1, x2 等变量。每行写一个方程。")

# 默认的一个例子
default_eq = "x + y + z = 6\n2x - y + z = 3\nx + y - z = 0"

# 获取用户输入
input_text = st.sidebar.text_area("输入方程组：", value=default_eq, height=200)
solve_btn = st.sidebar.button("🚀 开始求解")

if solve_btn or input_text:
    try:
        # --- 2. 数据解析与预处理 ---
        raw_lines = input_text.strip().split('\n')
        # 过滤空行
        lines = [line for line in raw_lines if line.strip()]
        
        if not lines:
            st.warning("请输入至少一个方程")
            st.stop()

        # 提取所有出现的变量符号
        # 先把等式两边的空格处理一下，并把所有字符拿出来找变量
        all_symbols = set()
        parsed_eqs = []
        
        for line in lines:
            # 处理等号：把 "2x + y = 5" 变成 "2x + y - 5" (即移项使得右边为0)
            if "=" in line:
                lhs, rhs = line.split("=")
                eq_expr = sp.sympify(lhs) - sp.sympify(rhs)
            else:
                # 如果没写等号，默认等于0
                eq_expr = sp.sympify(line)
            
            parsed_eqs.append(eq_expr)
            # 收集该方程里的所有变量
            all_symbols.update(eq_expr.free_symbols)
        
        # 对变量进行排序 (x, y, z) 或 (x1, x2...)
        sorted_symbols = sorted(list(all_symbols), key=lambda s: s.name)
        
        # 核心：转换成矩阵形式 Ax = b
        A, b = sp.linear_eq_to_matrix(parsed_eqs, sorted_symbols)
        
        # 构造增广矩阵 [A | b]
        aug_matrix = A.row_join(b)
        
        # 计算行最简形 (RREF) 用于展示阶梯化简结果
        rref_matrix, pivot_columns = aug_matrix.rref()
        
        # 计算秩
        rank_A = A.rank()
        rank_Aug = aug_matrix.rank()
        n_unknowns = len(sorted_symbols)

        # --- 3. 展示结果 ---
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("1. 矩阵提取")
            st.write("**系数矩阵 (Coefficient Matrix) A:**")
            st.latex(sp.latex(A))
            
            st.write("**未知数向量 x:**")
            st.latex(sp.latex(sp.Matrix(sorted_symbols)))
            
            st.write("**常数向量 b:**")
            st.latex(sp.latex(b))

        with col2:
            st.subheader("2. 增广矩阵 (Augmented Matrix)")
            st.write("构造 $(A | b)$ :")
            st.latex(sp.latex(aug_matrix))
            
            st.divider()
            st.subheader("3. 阶梯型化简 (RREF)")
            st.write("将增广矩阵化为**行最简阶梯形**：")
            st.latex(sp.latex(rref_matrix))

        st.markdown("---")
        
        # --- 4. 秩与解的判别 (核心逻辑) ---
        st.subheader("4. 秩的分析与判别 (Rouché–Capelli 定理)")
        
        # 显示数据
        st.markdown(f"""
        *   系数矩阵的秩 $R(A) = {rank_A}$
        *   增广矩阵的秩 $R(A|b) = {rank_Aug}$
        *   未知数个数 $n = {n_unknowns}$
        """)

        # 逻辑判断
        st.markdown("##### 📝 结论判定：")
        
        if rank_A != rank_Aug:
            st.error(f"因为 $R(A) \\neq R(A|b)$ ({rank_A} ≠ {rank_Aug})，所以方程组 **无解 (Inconsistent)**。")
        
        elif rank_A == rank_Aug:
            if rank_A == n_unknowns:
                st.success(f"因为 $R(A) = R(A|b) = n = {n_unknowns}$，所以方程组有 **唯一解 (Unique Solution)**。")
                # 求解
                solution = sp.solve_linear_system(aug_matrix, *sorted_symbols)
                st.write("##### ✅ 最终解：")
                for sym in sorted_symbols:
                    try:
                        val = solution.get(sym, "自由变量") # 实际上唯一解不会是自由变量，防止报错
                        st.latex(f"{sym.name} = {sp.latex(val)}")
                    except:
                        st.write(f"{sym.name}: 计算中...")

            elif rank_A < n_unknowns:
                free_vars_count = n_unknowns - rank_A
                st.warning(f"因为 $R(A) = R(A|b) = {rank_A} < n ({n_unknowns})$，所以方程组有 **无穷多解**。")
                st.info(f"自由变量个数为：$n - R(A) = {free_vars_count}$ 个")
                
                st.write("##### 🌊 通解形式：")
                # 使用 linsolve 获取通解
                gen_sol = sp.linsolve((A, b), sorted_symbols)
                # linsolve 返回的是一个集合，转成列表取第一个
                sol_list = list(gen_sol)[0]
                
                for sym, val in zip(sorted_symbols, sol_list):
                    st.latex(f"{sym.name} = {sp.latex(val)}")

    except Exception as e:
        st.error("发生了错误，请检查输入格式！")
        st.error(f"错误详情: {e}")
        st.write("参考格式：2x + y = 5")


