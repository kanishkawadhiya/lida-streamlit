import streamlit as st
from lida import Manager, TextGenerationConfig, llm
from lida.datamodel import Goal
from llmx import TextGenerator, TextGenerationResponse, Message
import os
import pandas as pd
import requests

class GeminiTextGenerator(TextGenerator):
    def __init__(self, api_key: str, model: str = "gemini-1.5-flash", **kwargs):
        super().__init__(provider="gemini", **kwargs)
        self.api_key = api_key
        self.model_name = model

    def generate(
        self,
        messages: list,
        config: TextGenerationConfig = TextGenerationConfig(),
        **kwargs
    ) -> TextGenerationResponse:
        
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
            
        contents = []
        system_instruction = None
        
        # 1. Map messages to a list of (role, text) pairs, separating system instructions
        raw_turns = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                system_instruction = {
                    "parts": [{"text": content}]
                }
            else:
                gemini_role = "model" if role == "assistant" else "user"
                raw_turns.append((gemini_role, content))
                
        # 2. Merge consecutive turns with the same role
        merged_turns = []
        for role, text in raw_turns:
            if merged_turns and merged_turns[-1][0] == role:
                prev_role, prev_text = merged_turns[-1]
                merged_turns[-1] = (role, prev_text + "\n\n" + text)
            else:
                merged_turns.append((role, text))
                
        # 3. Ensure the list starts with a 'user' turn
        if merged_turns and merged_turns[0][0] == "model":
            merged_turns.insert(0, ("user", "Let's start the analysis."))
            
        # 4. Ensure the list ends with a 'user' turn
        if merged_turns and merged_turns[-1][0] == "model":
            merged_turns.append(("user", "Please continue or complete the output."))
            
        # 5. Build final contents list
        for role, text in merged_turns:
            contents.append({
                "role": role,
                "parts": [{"text": text}]
            })
            
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        
        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": config.temperature,
                "maxOutputTokens": config.max_tokens or 2048,
            }
        }
        
        if system_instruction:
            payload["systemInstruction"] = system_instruction
            
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key.strip()
        }
        
        session = requests.Session()
        session.trust_env = False
        response = session.post(url, headers=headers, json=payload)
        
        if response.status_code != 200:
            raise Exception(f"Gemini API request failed with status code {response.status_code}: {response.text}")
            
        resp_json = response.json()
        
        try:
            generated_text = resp_json["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError) as e:
            raise Exception(f"Failed to parse Gemini API response: {resp_json}")
            
        msg_out = Message(role="assistant", content=generated_text)
        
        return TextGenerationResponse(
            text=[msg_out],
            config=payload["generationConfig"],
            response=resp_json,
            usage={"total_tokens": self.count_tokens(generated_text)}
        )

    def count_tokens(self, text) -> int:
        return len(text.split())

# Load environment variables manually from .env if present
def load_dotenv():
    if os.path.exists(".env"):
        with open(".env") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ[key.strip()] = val.strip()

load_dotenv()

# Make sure data directory exists
os.makedirs("data", exist_ok=True)

st.set_page_config(
    page_title="LIDA: AI Visualization & Infographics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;700;800&display=swap');
    
    /* Main App Customizations */
    .stApp {
        background-color: #f8fafc;
        background-image: 
            radial-gradient(circle at 10% 20%, rgba(99, 102, 241, 0.04) 0%, transparent 50%),
            radial-gradient(circle at 90% 80%, rgba(244, 63, 94, 0.04) 0%, transparent 50%);
        color: #0f172a;
        font-family: 'Inter', sans-serif;
    }
    
    /* Headers Styling */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        color: #0f172a;
    }
    
    .main-title {
        background: linear-gradient(135deg, #4f46e5 0%, #db2777 50%, #e11d48 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem !important;
        margin-bottom: 0.5rem;
        text-align: center;
        animation: fadeIn 1s ease-in-out;
    }
    
    .subtitle {
        color: #475569;
        font-size: 1.15rem;
        margin-bottom: 2rem;
        text-align: center;
        max-width: 800px;
        margin-left: auto;
        margin-right: auto;
        line-height: 1.6;
    }
    
    /* Glassmorphic Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.8);
        border: 1px solid rgba(15, 23, 42, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
        backdrop-filter: blur(12px);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.01), 0 2px 4px -1px rgba(0, 0, 0, 0.01);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.2);
        box-shadow: 0 12px 20px -5px rgba(99, 102, 241, 0.15), 0 8px 8px -6px rgba(99, 102, 241, 0.15);
    }
    
    /* Sidebar adjustments */
    [data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid rgba(15, 23, 42, 0.08);
    }
    
    /* Tab Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.02);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(15, 23, 42, 0.06);
    }
    
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px;
        color: #64748b;
        font-weight: 500;
        transition: all 0.2s;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        color: #0f172a;
        background-color: rgba(15, 23, 42, 0.04);
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(99, 102, 241, 0.1) !important;
        color: #4f46e5 !important;
    }
    
    /* Custom button styles */
    .stButton>button {
        background: linear-gradient(135deg, #4f46e5 0%, #db2777 100%);
        color: white;
        border: none;
        padding: 10px 24px;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.2);
    }
    
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(99, 102, 241, 0.3);
    }
    
    /* Animation definition */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
</style>
""", unsafe_allow_html=True)

# Main Title and Subtitle
st.markdown('<div class="main-title">LIDA Visualizer 📊</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Automatic generation of beautiful data visualizations and data-faithful infographics powered by LLMs</div>', unsafe_allow_html=True)

# Collapsible About Section
with st.expander("ℹ️ About LIDA & Getting Started"):
    st.markdown(
        """
        **LIDA** is a grammar-agnostic library for generating data visualizations and infographics.
        It works with multiple large language model providers and visualization libraries (matplotlib, seaborn, plotly, etc.).
        
        **How to run:**
        1. Ensure your OpenAI API key is entered in the sidebar (or loaded from environment variables/`.env`).
        2. Choose a dataset (or upload your own).
        3. Walk through the tabs below: **Summary**, **AI Goals**, and **Visualizations**.
        """
    )

st.sidebar.markdown("## ⚙️ Setup & Model API")

# Choose Provider
provider_choice = st.sidebar.selectbox(
    "Choose LLM Provider",
    options=["Google Gemini (Free)", "OpenAI"],
    index=0
)

# Initialize variables
api_key = None
selected_model = None

if provider_choice == "Google Gemini (Free)":
    # Google Gemini Settings
    st.sidebar.markdown("### 🔑 Gemini API Credentials")
    gemini_key = os.getenv("GEMINI_API_KEY")
    
    if not gemini_key:
        gemini_key = st.sidebar.text_input("Enter Gemini API key:", type="password")
        if gemini_key:
            gemini_key = gemini_key.strip()
            display_key = gemini_key[:2] + "*" * (len(gemini_key) - 5) + gemini_key[-3:]
            st.sidebar.markdown(f'<span style="color:#10b981;">✓ Key entered: {display_key}</span>', unsafe_allow_html=True)
        else:
            st.sidebar.markdown('<span style="color:#f43f5e;">⚠ Gemini API Key Required</span>', unsafe_allow_html=True)
            st.sidebar.markdown('Get a free API key from [Google AI Studio](https://aistudio.google.com/)')
    else:
        gemini_key = gemini_key.strip()
        display_key = gemini_key[:2] + "*" * (len(gemini_key) - 5) + gemini_key[-3:]
        st.sidebar.markdown(f'<span style="color:#10b981;">✓ Loaded from env: {display_key}</span>', unsafe_allow_html=True)
        
    api_key = gemini_key
    
    st.sidebar.markdown("### 🤖 Model Selection")
    gemini_models = ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.5-flash"]
    selected_model = st.sidebar.selectbox(
        'Choose a model',
        options=gemini_models,
        index=0  # Default to gemini-1.5-flash
    )
    
else:
    # OpenAI Settings
    st.sidebar.markdown("### 🔑 OpenAI API Credentials")
    openai_key = os.getenv("OPENAI_API_KEY")
    
    if not openai_key:
        openai_key = st.sidebar.text_input("Enter OpenAI API key:", type="password")
        if openai_key:
            openai_key = openai_key.strip()
            display_key = openai_key[:2] + "*" * (len(openai_key) - 5) + openai_key[-3:]
            st.sidebar.markdown(f'<span style="color:#10b981;">✓ Key entered: {display_key}</span>', unsafe_allow_html=True)
        else:
            st.sidebar.markdown('<span style="color:#f43f5e;">⚠ OpenAI API Key Required</span>', unsafe_allow_html=True)
    else:
        openai_key = openai_key.strip()
        display_key = openai_key[:2] + "*" * (len(openai_key) - 5) + openai_key[-3:]
        st.sidebar.markdown(f'<span style="color:#10b981;">✓ Loaded from env: {display_key}</span>', unsafe_allow_html=True)
        
    api_key = openai_key
    
    st.sidebar.markdown("### 🤖 Model Selection")
    openai_models = ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-4", "gpt-3.5-turbo"]
    selected_model = st.sidebar.selectbox(
        'Choose a model',
        options=openai_models,
        index=1  # Default to gpt-4o-mini
    )

# Step 2 - Select dataset and summarization method
if api_key:
    # Temperature Slider
    temperature = st.sidebar.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1
    )

    use_cache = st.sidebar.checkbox("Use cache", value=True)

    # Dataset Selection
    st.sidebar.markdown("### 📂 Data Source")
    datasets = [
        {"label": "Select a dataset", "url": None},
        {"label": "🛍️ E-Commerce Customers (Local)", "url": "data/ecommerce_customers.csv"},
        {"label": "🚗 Cars (Remote)", "url": "https://raw.githubusercontent.com/uwdata/draco/master/data/cars.csv"},
        {"label": "🌦️ Weather (Remote)", "url": "https://raw.githubusercontent.com/uwdata/draco/master/data/weather.json"},
    ]

    selected_dataset_label = st.sidebar.selectbox(
        'Choose a dataset',
        options=[dataset["label"] for dataset in datasets],
        index=1  # Default to E-Commerce Customers
    )

    upload_own_data = st.sidebar.checkbox("Upload your own data")

    selected_dataset = None
    if upload_own_data:
        uploaded_file = st.sidebar.file_uploader("Choose a CSV or JSON file", type=["csv", "json"])

        if uploaded_file is not None:
            file_name, file_extension = os.path.splitext(uploaded_file.name)
            if file_extension.lower() == ".csv":
                data = pd.read_csv(uploaded_file)
            elif file_extension.lower() == ".json":
                data = pd.read_json(uploaded_file)

            uploaded_file_path = os.path.join("data", uploaded_file.name)
            data.to_csv(uploaded_file_path, index=False)
            selected_dataset = uploaded_file_path
            
            exists = False
            for d in datasets:
                if d["label"] == file_name:
                    exists = True
                    break
            if not exists:
                datasets.append({"label": f"📤 {file_name}", "url": uploaded_file_path})
    else:
        selected_dataset = datasets[[dataset["label"] for dataset in datasets].index(selected_dataset_label)]["url"]

    # Summarization Selector
    st.sidebar.markdown("### 📋 Summarization Method")
    summarization_methods = [
        {"label": "llm", "description": "Uses LLM to annotate the summary with semantic types and description."},
        {"label": "default", "description": "Uses dataset column statistics and names as the summary."},
        {"label": "columns", "description": "Uses only column names as the summary."}
    ]

    selected_method_label = st.sidebar.selectbox(
        'Choose a method',
        options=[method["label"] for method in summarization_methods],
        index=0
    )

    selected_method = summarization_methods[[method["label"] for method in summarization_methods].index(selected_method_label)]["label"]
    selected_summary_method_description = summarization_methods[[method["label"] for method in summarization_methods].index(selected_method_label)]["description"]
    st.sidebar.markdown(f'<span style="font-size:0.85rem; color:#94a3b8;">{selected_summary_method_description}</span>', unsafe_allow_html=True)

    # Goal & Visualization Sidebar Configs
    st.sidebar.markdown("### 🎯 Goal Options")
    num_goals = st.sidebar.slider("Number of goals to generate", min_value=1, max_value=10, value=4)
    own_goal = st.sidebar.checkbox("Add Your Own Goal")
    user_goal = None
    if own_goal:
        user_goal = st.sidebar.text_input("Describe Your Custom Goal")

    st.sidebar.markdown("### 🎨 Visualization Settings")
    visualization_libraries = ["seaborn", "matplotlib", "plotly"]
    selected_library = st.sidebar.selectbox('Choose a library', options=visualization_libraries, index=0)
    num_visualizations = st.sidebar.slider("Number of visualization candidates", min_value=1, max_value=10, value=2)

else:
    st.info("To continue, please enter your API key in the sidebar.")

# Render Data Preview if Selected
if api_key and selected_dataset:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.write("### 📊 Dataset Overview & Preview")
    try:
        if selected_dataset.endswith(".csv"):
            df_preview = pd.read_csv(selected_dataset)
        elif selected_dataset.endswith(".json"):
            df_preview = pd.read_json(selected_dataset)
        else:
            df_preview = pd.read_csv(selected_dataset)
            
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rows", f"{df_preview.shape[0]:,}")
        with col2:
            st.metric("Total Columns", f"{df_preview.shape[1]}")
        with col3:
            if "Annual_Income_k$" in df_preview.columns:
                st.metric("Avg Annual Income", f"${df_preview['Annual_Income_k$'].mean():.1f}k")
            elif "price" in df_preview.columns:
                st.metric("Avg Price", f"${df_preview['price'].mean():.1f}")
            else:
                st.metric("Missing Cells", df_preview.isnull().sum().sum())
        with col4:
            if "Spending_Score" in df_preview.columns:
                st.metric("Avg Spending Score", f"{df_preview['Spending_Score'].mean():.1f}/100")
            elif "mpg" in df_preview.columns:
                st.metric("Avg MPG", f"{df_preview['mpg'].mean():.1f}")
            else:
                st.metric("Data Types Count", len(df_preview.dtypes.unique()))
        
        st.dataframe(df_preview.head(10), use_container_width=True)
    except Exception as e:
        st.error(f"Could not load preview: {e}")
    st.markdown('</div>', unsafe_allow_html=True)

# Step 3 - LIDA Processing & Outputs
if api_key and selected_dataset and selected_method:
    try:
        if provider_choice == "Google Gemini (Free)":
            lida = Manager(text_gen=GeminiTextGenerator(api_key=api_key, model=selected_model))
        else:
            lida = Manager(text_gen=llm("openai", api_key=api_key))
        textgen_config = TextGenerationConfig(
            n=1,
            temperature=temperature,
            model=selected_model,
            use_cache=use_cache
        )
    except Exception as e:
        st.error(f"Failed to initialize LIDA: {e}")
        lida = None

    if lida:
        # Create tabs for clean presentation
        tab_summary, tab_goals, tab_viz = st.tabs([
            "📋 Summary & Schema", 
            "🎯 AI Exploration Goals", 
            "🎨 Generated Visualizations"
        ])

        # Tab 1: Summarize Dataset
        with tab_summary:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.write("## 📋 Dataset Summary")
            with st.spinner("Summarizing dataset..."):
                try:
                    summary = lida.summarize(
                        selected_dataset,
                        summary_method=selected_method,
                        textgen_config=textgen_config
                    )
                except Exception as e:
                    st.error(f"Error generating summary: {e}")
                    summary = None

            if summary:
                if "dataset_description" in summary:
                    st.markdown(f"**Dataset Description:** {summary['dataset_description']}")
                
                if "fields" in summary:
                    st.write("### Field Descriptions & Schema")
                    fields = summary["fields"]
                    nfields = []
                    for field in fields:
                        flatted_fields = {}
                        flatted_fields["column"] = field["column"]
                        for row in field["properties"].keys():
                            if row != "samples":
                                flatted_fields[row] = field["properties"][row]
                            else:
                                flatted_fields[row] = str(field["properties"][row])
                        nfields.append(flatted_fields)
                    nfields_df = pd.DataFrame(nfields)
                    st.dataframe(nfields_df, use_container_width=True)
                else:
                    st.write(str(summary))
            st.markdown('</div>', unsafe_allow_html=True)

        # Tab 2: Goal Generation
        with tab_goals:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.write("## 🎯 AI-Generated Analytical Goals")
            
            if summary:
                with st.spinner("Generating analytical goals..."):
                    try:
                        goals = lida.goals(summary, n=num_goals, textgen_config=textgen_config)
                    except Exception as e:
                        st.error(f"Error generating goals: {e}")
                        goals = []

                if goals:
                    st.write(f"Generated **{len(goals)}** potential exploration pathways based on your data:")
                    goal_questions = [goal.question for goal in goals]

                    if own_goal and user_goal:
                        new_goal = Goal(question=user_goal, visualization=user_goal, rationale="")
                        goals.append(new_goal)
                        goal_questions.append(new_goal.question)

                    selected_goal = st.selectbox('Choose a goal to inspect & visualize', options=goal_questions, index=0)

                    selected_goal_index = goal_questions.index(selected_goal)
                    selected_goal_object = goals[selected_goal_index]
                    
                    st.markdown(f"""
                    <div style="background: rgba(99, 102, 241, 0.05); border-left: 4px solid #6366f1; padding: 15px; border-radius: 4px; margin: 15px 0;">
                        <h4 style="margin: 0; color: #a78bfa;">Selected Exploration Pathway</h4>
                        <p style="margin: 5px 0 0 0; font-size: 1.1rem; font-weight: 500;">{selected_goal_object.question}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown(f"**Visualization Strategy:** {selected_goal_object.visualization}")
                    if selected_goal_object.rationale:
                        st.markdown(f"**Rationale:** {selected_goal_object.rationale}")
                else:
                    st.info("No goals generated. Check 'Add Your Own Goal' in the sidebar to define one manually.")
                    if own_goal and user_goal:
                        selected_goal_object = Goal(question=user_goal, visualization=user_goal, rationale="")
                    else:
                        selected_goal_object = None
            else:
                st.warning("Please wait for summary generation to finish first.")
                selected_goal_object = None
            st.markdown('</div>', unsafe_allow_html=True)

        # Tab 3: Visualization Generation
        with tab_viz:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.write("## 🎨 Generated Visualizations")
            
            if selected_goal_object:
                with st.spinner(f"Generating charts using {selected_library}..."):
                    try:
                        viz_textgen_config = TextGenerationConfig(
                            n=num_visualizations, 
                            temperature=temperature,
                            model=selected_model,
                            use_cache=use_cache
                        )
                        
                        visualizations = lida.visualize(
                            summary=summary,
                            goal=selected_goal_object,
                            textgen_config=viz_textgen_config,
                            library=selected_library
                        )
                    except Exception as e:
                        st.error(f"Error generating visualizations: {e}")
                        visualizations = []

                if visualizations:
                    st.write(f"Generated **{len(visualizations)}** visualization candidate(s):")
                    viz_titles = [f'Chart Option {i+1}' for i in range(len(visualizations))]

                    selected_viz_title = st.selectbox('Choose a chart option to display', options=viz_titles, index=0)
                    selected_viz = visualizations[viz_titles.index(selected_viz_title)]

                    # Show image and code side-by-side
                    col_chart, col_code = st.columns([3, 2])
                    
                    with col_chart:
                        st.write("### Chart Preview")
                        if selected_viz.raster:
                            from PIL import Image
                            import io
                            import base64

                            try:
                                imgdata = base64.b64decode(selected_viz.raster)
                                img = Image.open(io.BytesIO(imgdata))
                                st.image(img, caption=selected_viz_title, use_container_width=True)
                            except Exception as e:
                                st.error(f"Failed to display chart image: {e}")
                        else:
                            st.info("No raster image generated for this visualization.")
                            
                    with col_code:
                        st.write("### Python Source Code")
                        st.code(selected_viz.code, language="python")
                else:
                    st.info("No visualizations generated. Try adjusting your goal or selecting a different library (e.g. Seaborn or Matplotlib).")
            else:
                st.warning("Please select or define an analytical goal in the 'AI Exploration Goals' tab first.")
            st.markdown('</div>', unsafe_allow_html=True)
