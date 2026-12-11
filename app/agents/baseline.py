from langchain_core.prompts import ChatPromptTemplate

from app.llm import get_llm


llm = get_llm()


prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are a technical research assistant.

        Answer the user's research question
        using only the supplied source material.

        Rules:
        1. Do not invent facts.
        2. Mention unknown information.
        3. Identify conflicting information.
        4. Include source URLs for supported claims.
        5. Clearly mention limitations.
        """
    ),

    (
        "human",
        """
        Research Question:

        {question}

        Source Material:

        {context}
        """
    )

])


baseline_chain = prompt | llm


def run_baseline(question: str, context: str):

    response = baseline_chain.invoke({

        "question": question,

        "context": context

    })

    return response.content