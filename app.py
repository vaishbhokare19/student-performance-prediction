
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. CUSTOM CSS DESIGN
# ==========================================

st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #F4F7FB;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #14243A;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #14243A !important;
}

/* General paragraph text */
.stMarkdown p {
    color: #334155 !important;
}

/* Fix bullet points and numbered lists */
.stMarkdown li {
    color: #334155 !important;
    font-size: 16px !important;
    line-height: 2 !important;
}

/* Fix list markers */
.stMarkdown ul,
.stMarkdown ol {
    color: #334155 !important;
}

/* Ensure all main content text is readable */
[data-testid="stMain"] [data-testid="stMarkdownContainer"] {
    color: #334155 !important;
}

/* Keep main headings dark */
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
.stMarkdown h4 {
    color: #14243A !important;
}

/* Main title */
.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #14243A;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
    margin-bottom: 25px;
}

/* Welcome banner */
.hero {
    background: linear-gradient(120deg, #14243A, #176B87);
    padding: 32px;
    border-radius: 18px;
    color: #FFFFFF !important;
    margin-bottom: 25px;
}

.hero h2 {
    color: #FFFFFF !important;
    font-size: 28px;
}

.hero p {
    color: #E0F2FE !important;
    font-size: 15px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF !important;
    padding: 20px !important;
    border-radius: 14px !important;
    border: 1px solid #DCE5EF !important;
    box-shadow: 0 3px 12px rgba(20, 36, 58, 0.06);
}

/* Metric labels */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p,
[data-testid="stMetricLabel"] label {
    color: #52647A !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

/* Metric values */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #14243A !important;
    font-size: 28px !important;
    font-weight: 800 !important;
}

/* Metric delta */
[data-testid="stMetricDelta"] {
    color: #176B87 !important;
}

/* Highlight cards */
.metric-card {
    background: #FFFFFF;
    padding: 24px;
    border-radius: 15px;
    border: 1px solid #DCE5EF;
    box-shadow: 0 3px 12px rgba(20, 36, 58, 0.04);
    min-height: 150px;
}

.metric-card h3 {
    color: #176B87 !important;
}

.metric-card p {
    color: #475569 !important;
}

/* Section heading */
.section-title {
    color: #14243A;
    font-size: 22px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Prediction result */
.result-card {
    background: #FFFFFF;
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #DCE5EF;
    text-align: center;
    margin-top: 20px;
    box-shadow: 0 4px 15px rgba(20,36,58,0.05);
}

/* Buttons */
div.stButton > button {
    background-color: #176B87;
    color: #FFFFFF !important;
    border-radius: 10px;
    border: none;
    padding: 12px 22px;
    font-weight: 600;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #124F68;
    color: #FFFFFF !important;
}

/* Input labels */
.stSlider label,
.stSelectbox label {
    color: #14243A !important;
    font-weight: 600 !important;
}

/* Input container */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
    border-color: #DCE5EF;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD MACHINE LEARNING MODEL
# ==========================================

try:
    saved_data = joblib.load("student_model.pkl")

    model = saved_data["model"]
    accuracy = saved_data["accuracy"]

    data = pd.read_csv("student_data.csv")

except FileNotFoundError:
    st.error(
        "Model or dataset not found. "
        "Please run train_model.py first."
    )
    st.stop()


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

with st.sidebar:

    st.markdown("# 🎓 Student AI")

    st.markdown(
        "### Academic Performance System"
    )

    st.markdown("---")

    st.markdown("### MAIN MENU")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Prediction",
            "Analytics",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### 🤖 Machine Learning")

    st.write("Algorithm: Decision Tree")

    st.write("Dataset: 500 Records")

    st.write("Model: Trained")

    st.markdown("---")

    st.caption("M.Tech First Year")

    st.caption("Data Science Mini Project")


# ==========================================
# 5. DASHBOARD PAGE
# ==========================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h2>Welcome to Student Performance AI 👋</h2>
        <p>
        Analyze academic indicators and predict student
        performance using Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="main-title">Dashboard Overview</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Your academic analytics at a glance</div>',
        unsafe_allow_html=True
    )

    # Dataset statistics
    total = len(data)

    passed = int((data["Result"] == 1).sum())

    failed = int((data["Result"] == 0).sum())

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        total
    )

    col2.metric(
        "Pass Records",
        passed
    )

    col3.metric(
        "Fail Records",
        failed
    )

    col4.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    # Project highlights
    st.markdown(
        '<div class="section-title">Project Highlights</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("""
        <div class="metric-card">
            <h3>🤖 Machine Learning</h3>
            <p>
            Decision Tree Classification is used to learn
            patterns from student academic records.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="metric-card">
            <h3>📊 Data Analytics</h3>
            <p>
            Explore attendance, study hours, marks and
            student performance through visualizations.
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Pass fail chart
    st.markdown(
        '<div class="section-title">Student Result Distribution</div>',
        unsafe_allow_html=True
    )

    fig, ax = plt.subplots(figsize=(8, 3))

    ax.bar(
        ["Fail", "Pass"],
        [failed, passed],
        color=["#F28B82", "#35A78B"],
        width=0.5
    )

    ax.set_ylabel("Number of Students")
    ax.set_title("Pass and Fail Distribution")

    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "Go to Prediction to check an individual student's "
        "predicted academic performance."
    )


# ==========================================
# 6. PREDICTION PAGE
# ==========================================

elif page == "Prediction":

    st.markdown(
        '<div class="main-title">Student Performance Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Enter academic details to generate an ML prediction.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 📝 Student Academic Details")

    with st.container(border=True):

        col1, col2 = st.columns(2)

        with col1:

            study = st.slider(
                "📚 Daily Study Hours",
                0.5, 10.0, 5.0, 0.5
            )

            attendance = st.slider(
                "📅 Attendance Percentage",
                40, 100, 80
            )

            previous = st.slider(
                "📖 Previous Examination Score",
                20, 100, 70
            )

        with col2:

            assignments = st.slider(
                "📋 Assignment Completion (%)",
                30, 100, 80
            )

            sleep = st.slider(
                "😴 Daily Sleep Hours",
                4.0, 10.0, 7.0, 0.5
            )

        predict_button = st.button(
            "🔍 Predict Student Performance",
            use_container_width=True
        )

    # Prediction
    if predict_button:

        input_data = pd.DataFrame([{
            "Study_Hours": study,
            "Attendance": attendance,
            "Previous_Score": previous,
            "Assignments": assignments,
            "Sleep_Hours": sleep
        }])

        prediction = int(
            model.predict(input_data)[0]
        )

        probabilities = model.predict_proba(input_data)[0]

        class_index = list(model.classes_).index(prediction)

        confidence = probabilities[class_index] * 100

        st.markdown("### 📊 Prediction Report")

        st.markdown(
            '<div class="result-card">',
            unsafe_allow_html=True
        )

        if prediction == 1:

            st.markdown(
                "<h1 style='color:#15966B !important;'>🎉 PASS</h1>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<h3 style='color:#14243A !important;'>"
                "Positive Performance Prediction</h3>",
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                "<h1 style='color:#DC5656 !important;'>⚠️ FAIL</h1>",
                unsafe_allow_html=True
            )

            st.markdown(
                "<h3 style='color:#14243A !important;'>"
                "Academic Improvement May Be Needed</h3>",
                unsafe_allow_html=True
            )

        st.markdown(
            f"<h2 style='color:#176B87 !important;'>"
            f"{confidence:.2f}%</h2>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<p style='color:#64748B !important;'>"
            "Model Confidence for Predicted Class</p>",
            unsafe_allow_html=True
        )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

        st.progress(float(confidence / 100))

        st.caption(
            "Confidence is the model's estimated probability "
            "for the predicted class, not a guarantee of actual results."
        )

        st.markdown("#### Entered Student Details")

        st.dataframe(
            input_data,
            use_container_width=True
        )


# ==========================================
# 7. ANALYTICS PAGE
# ==========================================

elif page == "Analytics":

    st.markdown(
        '<div class="main-title">Student Data Analytics 📈</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Explore patterns in student academic records.</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Dataset Preview")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    # Result distribution
    counts = data["Result"].value_counts().reindex(
        [0, 1],
        fill_value=0
    )

    st.markdown("### Student Result Distribution")

    col1, col2 = st.columns(2)

    with col1:

        fig, ax = plt.subplots()

        ax.pie(
            counts.values,
            labels=["Fail", "Pass"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#F28B82", "#35A78B"]
        )

        ax.set_title("Pass vs Fail Percentage")

        st.pyplot(fig)
        plt.close(fig)

    with col2:

        fig, ax = plt.subplots()

        ax.bar(
            ["Fail", "Pass"],
            counts.values,
            color=["#F28B82", "#35A78B"]
        )

        ax.set_title("Number of Students")

        ax.set_ylabel("Students")

        st.pyplot(fig)
        plt.close(fig)

    # Scatter plot
    st.markdown("### Study Hours vs Previous Score")

    fig, ax = plt.subplots()

    for result, label, color in [
        (0, "Fail", "#E57373"),
        (1, "Pass", "#26A69A")
    ]:

        subset = data[data["Result"] == result]

        ax.scatter(
            subset["Study_Hours"],
            subset["Previous_Score"],
            label=label,
            alpha=0.6,
            color=color
        )

    ax.set_xlabel("Study Hours")

    ax.set_ylabel("Previous Score")

    ax.legend()

    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)

    # Statistics
    st.markdown("### Statistical Summary")

    st.dataframe(
        data.describe(),
        use_container_width=True
    )

    # Feature importance
    st.markdown("### Model Feature Importance")

    importance = pd.DataFrame({
        "Feature": model.feature_names_in_,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "Importance",
        ascending=True
    )

    fig, ax = plt.subplots()

    ax.barh(
        importance["Feature"],
        importance["Importance"],
        color="#176B87"
    )

    ax.set_xlabel("Importance")

    ax.set_title("Decision Tree Feature Importance")

    st.pyplot(fig)
    plt.close(fig)


# ==========================================
# 8. ABOUT PAGE
# ==========================================

elif page == "About":

    st.markdown(
        '<div class="main-title">About This Project 🎓</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Student Performance Prediction Using Machine Learning</div>',
        unsafe_allow_html=True
    )

    st.markdown("### 🎯 Project Objective")

    st.write(
        "To develop a Machine Learning application that "
        "predicts student academic performance based on "
        "academic and behavioral indicators."
    )

    st.markdown("### ⚙️ Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - Pandas
    - NumPy
    - Scikit-learn
    - Matplotlib
    """)

    st.markdown("### 🧠 Machine Learning Algorithm")

    st.write("Decision Tree Classifier")

    st.markdown("### 📂 Dataset")

    st.write("500 synthetically generated student records.")

    st.markdown("### 🔮 Future Scope")

    st.markdown("""
    - Use real-world student datasets.
    - Compare multiple classification algorithms.
    - Improve prediction performance.
    - Add downloadable student reports.
    - Develop a more advanced student analytics system.
    """)

    st.info(
        "This project is an educational prototype. "
        "Predictions should not be used for actual academic decisions."
    )


# ==========================================
# 9. FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; padding:15px;">
        <p style="color:#64748B !important;">
        🎓 Student Performance Prediction System
        <br>
        M.Tech First Year | Data Science Mini Project
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
