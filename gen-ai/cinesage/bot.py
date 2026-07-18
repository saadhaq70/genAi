from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = init_chat_model("mistral-medium-latest")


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
    Give an overall opinion in 3-5 sentences.

    If the summary lacks enough information for any section, explicitly state that there is insufficient information instead of making assumptions.
    """)


prompt = input("enter the movie summary: ")
final_prompt = movie_prompt.invoke({"summary": prompt})

response = model.invoke(final_prompt, temperature=0.7)
print(response.content)
