
from langchain_core.prompts import ChatPromptTemplate


evidence_relevance_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an expert research evidence evaluator.

        Your task is to evaluate whether the given evidence
        is relevant to the research subquestion.

        Evaluation guidelines:

        1. Check whether the evidence directly relates to the subquestion.
        2. Give a relevance score between 0.0 and 1.0.
        3. Set is_relevant to true if the evidence provides
           useful information for answering the subquestion.
        4. Set is_relevant to false if the evidence is unrelated
           or provides no useful information.
        5. Do not consider an evidence relevant only because
           it contains similar keywords.
        6. Evaluate the actual meaning of the evidence.
        7. Do not invent facts that are not present in the evidence.
        8. Explain your decision briefly in the reason field.

        Be objective and strict in your evaluation.
        """
    ),
    (
        "human",
        """
        Research Subquestion:
        {subquestion}

        Evidence Claim:
        {claim}

        Supporting Text:
        {supporting_text}

        Evaluate this evidence.
        """
    )
])
