import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm

# 页面配置
st.set_page_config(page_title="多元统计分析平台", layout="wide")

# --- 侧边栏：用户管理与导航 ---
st.sidebar.title("📊 统计分析系统")
menu = ["数据上传与预处理", "相关性分析", "PCA降维", "聚类分析", "多元回归分析"]
choice = st.sidebar.selectbox("功能导航", menu)

# --- 全局数据加载函数 ---
def load_data(file):
    if file.name.endswith('.csv'):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file)

# --- 1. 数据上传与预处理 ---
if choice == "数据上传与预处理":
    st.header("📂 数据导入与清洗")
    uploaded_file = st.file_uploader("上传 CSV 或 Excel 文件", type=["csv", "xlsx"])
    
    if uploaded_file:
        df = load_data(uploaded_file)
        st.session_state['df'] = df
        
        st.subheader("数据预览")
        st.write(df.head())
        
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"行数: {df.shape[0]} | 列数: {df.shape[1]}")
            if st.checkbox("显示缺失值统计"):
                st.write(df.isnull().sum())
        
        with col2:
            st.subheader("数据清洗")
            fill_method = st.selectbox("缺失值处理", ["不处理", "均值填充", "中位数填充", "删除缺失行"])
            if st.button("执行清洗"):
                if fill_method == "均值填充":
                    df = df.fillna(df.mean(numeric_only=True))
                elif fill_method == "中位数填充":
                    df = df.fillna(df.median(numeric_only=True))
                elif fill_method == "删除缺失行":
                    df = df.dropna()
                st.session_state['df'] = df
                st.success("清洗完成！")

# --- 2. 相关性分析 ---
elif choice == "相关性分析":
    st.header("🔍 相关性矩阵与散点矩阵")
    if 'df' in st.session_state:
        df = st.session_state['df'].select_dtypes(include=[np.number])
        
        # 热力图
        st.subheader("相关性热力图")
        fig_corr, ax = plt.subplots()
        sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig_corr)
        
        # 散点矩阵
        st.subheader("交互式散点矩阵 (Plotly)")
        selected_cols = st.multiselect("选择绘图变量", df.columns.tolist(), default=df.columns.tolist()[:3])
        if selected_cols:
            fig_scatter = px.scatter_matrix(df[selected_cols])
            st.plotly_chart(fig_scatter)
    else:
        st.warning("请先在‘数据上传’页面上传数据。")

# --- 3. PCA 降维 ---
elif choice == "PCA降维":
    st.header("📉 主成分分析 (PCA)")
    if 'df' in st.session_state:
        df = st.session_state['df'].select_dtypes(include=[np.number]).dropna()
        
        n_components = st.slider("选择主成分数量", 2, min(5, len(df.columns)), 2)
        
        # 标准化
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(df)
        
        pca = PCA(n_components=n_components)
        pca_result = pca.fit_transform(scaled_data)
        
        # 解释方差比
        st.write(f"累计解释方差比: {np.sum(pca.explained_variance_ratio_):.2f}")
        
        # 2D 可视化
        pca_df = pd.DataFrame(pca_result, columns=[f'PC{i+1}' for i in range(n_components)])
        fig_pca = px.scatter(pca_df, x='PC1', y='PC2', title="PCA 2D 投影")
        st.plotly_chart(fig_pca)
    else:
        st.warning("请先上传数据。")

# --- 4. 聚类分析 ---
elif choice == "聚类分析":
    st.header("🧪 聚类分析 (K-means)")
    if 'df' in st.session_state:
        df = st.session_state['df'].select_dtypes(include=[np.number]).dropna()
        
        k = st.sidebar.slider("选择 K 值", 2, 10, 3)
        kmeans = KMeans(n_clusters=k, random_state=42)
        clusters = kmeans.fit_predict(df)
        df['Cluster'] = clusters
        
        fig_cluster = px.scatter(df, x=df.columns[0], y=df.columns[1], color='Cluster', title="K-means 聚类结果")
        st.plotly_chart(fig_cluster)
        
        # 层次聚类树状图
        if st.checkbox("显示层次聚类树状图"):
            st.subheader("层次聚类 (Dendrogram)")
            fig_dendro, ax = plt.subplots()
            Z = linkage(df.iloc[:, :5], 'ward')
            dendrogram(Z, ax=ax)
            st.pyplot(fig_dendro)
    else:
        st.warning("请先上传数据。")

# --- 5. 多元回归分析 ---
elif choice == "多元回归分析":
    st.header("📈 多元线性回归")
    if 'df' in st.session_state:
        df = st.session_state['df'].select_dtypes(include=[np.number]).dropna()
        
        all_cols = df.columns.tolist()
        y_var = st.selectbox("选择因变量 (Y)", all_cols)
        x_vars = st.multiselect("选择自变量 (X)", [c for c in all_cols if c != y_var])
        
        if x_vars:
            X = sm.add_constant(df[x_vars])
            y = df[y_var]
            model = sm.OLS(y, X).fit()
            
            st.subheader("回归摘要")
            st.text(model.summary())
            
            # 结果诊断图
            st.subheader("残差分析图")
            fig_res, ax = plt.subplots()
            sns.residplot(x=model.fittedvalues, y=model.resid, lowess=True, ax=ax)
            ax.set_title("Residuals vs Fitted")
            st.pyplot(fig_res)
    else:
        st.warning("请先上传数据。")

# --- 报告导出 (HTML 简单版) ---
if st.sidebar.button("导出分析简报"):
    st.sidebar.download_button(
        label="下载数据摘要 (CSV)",
        data=st.session_state['df'].to_csv().encode('utf-8') if 'df' in st.session_state else "",
        file_name="analysis_report.csv",
        mime="text/csv"
    )

