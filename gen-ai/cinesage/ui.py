import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate

load_dotenv()

st.set_page_config(page_title="Movie Analyzer", page_icon="🎬", layout="centered")

st.title("🎬 AI Movie Critic")
st.write(
    "Paste a movie summary below and get an expert-style analysis covering genre, "
    "plot, characters, themes, strengths/weaknesses, target audience, and a predicted IMDb rating."
)

movie_prompt = PromptTemplate.from_template("""
    You are an expert movie critic and film analyst.

    The user will provide a summary of a movie. Analyze the movie based ONLY on the information in the summary. Do not assume or invent details that are not mentioned.

    Movie Summary:
    {summary}

    Provide your analysis in the following format:

    ## Genre
    Infer the most likely genre(s) and explain why.

    ## Plot Analysis
    Discuss the structure, pacing, and overall storyline.

    ## Characters
    Analyze the main characters, their motivations, and development based on the summary.

    ## Themes
    Identify the central themes and messages.

    ## Strengths
    Mention the strongest aspects of the story.

    ## Weaknesses
    Point out any potential flaws or areas that could be improved.

    ## Target Audience
    Who is this movie likely intended for?

    ## Predicted IMDb Rating
    Estimate an IMDb rating out of 10 based only on the summary and justify your estimate.

    ## Final Verdict
    Give an overall opinion in 3–5 sentences.

    If the summary lacks enough information for any section, explicitly state that there is insufficient information instead of making assumptions.
    """)


@st.cache_resource
def get_model():
    return init_chat_model("mistral-medium-latest", temperature=0.7)


with st.form("summary_form"):
    summary = st.text_area(
        "Movie Summary",
        height=220,
        placeholder="e.g. A washed-up boxer gets one last shot at redemption when he trains a young fighter from his old neighborhood...",
    )
    submitted = st.form_submit_button("Analyze Movie", use_container_width=True)

if submitted:
    if not summary or not summary.strip():
        st.warning("Please enter a movie summary first.")
    else:
        model = get_model()
        final_prompt = movie_prompt.invoke({"summary": summary})

        with st.spinner("Analyzing the movie..."):
            try:
                response = model.invoke(final_prompt)
                st.markdown("---")
                st.markdown(response.content)
            except Exception as e:
                st.error(f"Something went wrong while calling the model: {e}")

st.markdown("---")
st.caption(
    "Note: this app expects a `MISTRAL_API_KEY` (or relevant provider key) available via a `.env` file "
    "or environment variable, since it uses `langchain`'s `init_chat_model`."
)