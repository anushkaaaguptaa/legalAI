# %%

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain


# %%
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    google_api_key="AIzaSyB3kerSj-u1oSxzKx5QGjNy3Xp_TZ9EX9E",
    temperature=0.2  # Keeps responses factual
)


# %%
from langchain.chains import LLMChain


# %%
from langchain.prompts import PromptTemplate

# %%
memory = ConversationBufferMemory(memory_key="history", return_messages=True)


# %%
prompt_template = """
You are a helpful legal assistant.
Answer the user's queries in **short, point-wise format**.
If the question is about law, be concise and clear.
Do not include unnecessary explanations unless asked.

Conversation history:
{history}

User: {input}
Assistant:"""

prompt = PromptTemplate(
    input_variables=["history", "input"],
    template=prompt_template
)

# Conversation chain with prompt
conversation = ConversationChain(
    llm=llm,
    memory=memory,
    prompt=prompt,
    verbose=True
)

# %%

def legal_bot(query: str) -> str:
    """
    Takes a legal question as input and returns the bot's response,
    keeping chat history for context.
    """
    return conversation.predict(input=query)




# %%
# Example usage:
print(legal_bot("What is the difference between bail and parole?"))


# %%
print(legal_bot("And how does parole work in India?"))  # remembers previous question

# %%


# %%



