import asyncio

from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from ragas.embeddings import LangchainEmbeddingsWrapper, BaseRagasEmbedding, embedding_factory
from ragas.llms import LangchainLLMWrapper

from vector import retriever, embeddings
from ragas.dataset_schema import SingleTurnSample
from datasets import Dataset
from ragas.llms import llm_factory
from openai import AsyncOpenAI, OpenAI
from ragas.metrics import NumericMetric
from ragas.metrics.collections import Faithfulness, ContextPrecision, AnswerRelevancy
from deepeval.metrics import FaithfulnessMetric, ContextualRecallMetric, ContextualPrecisionMetric, HallucinationMetric
from deepeval import evaluate
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

model = OllamaLLM(model="llama3.2")
client = AsyncOpenAI(
        base_url="http://localhost:11434/v1",
        api_key="",
    )
llm = llm_factory("llama3.2", provider="openai", client=client)

# QUESTION - How is the pepperoni pizza and how long does it take to get?

template = """
You are an expert in answering questions about a pizza restaurant
Here are some relevant reviews : {reviews}

Here is the question to answer: {question}
"""

prompt = ChatPromptTemplate.from_template(template=template)
chain = prompt | model

evaluation_data = {
    "question": [],
    "answer": [],
    "contexts": [],
    "ground_truth": [],
}

# while True:
#     print("\n\n------------------------------------------\n")
#     question = input("Submit your query here (q to quit): ")
#     if question == "q":
#         break
question = "How is the pepperoni pizza and how long does it take to get?"
reviews = retriever.invoke(question)
result = chain.invoke({
    "reviews": reviews,
    "question": question,
})
evaluation_data["question"].append(question)
evaluation_data["answer"].append(result)
evaluation_data["contexts"].append([doc.page_content for doc in reviews])
evaluation_data["ground_truth"].append("Overall ratings suggest that the pepperoni pizza is great. It is mentioned that it takes around 30 mins to get the pepperoni pizza. One user noted that the number of pepperoni pieces were less. The placement of pepperoni is also appreciated")
print(result)


async def evaluate_response():
    context_precision = ContextPrecision(llm=llm)
    print("CONTEXTS SENT \n")
    print(evaluation_data["contexts"][0])
    cp_score = await context_precision.ascore(user_input=evaluation_data["question"][0],
                                              reference="The pepperoni pizza is delicious. The pieces of pepperoni are spread well and looks good. It takes around 30 minutes for the pizza to get delivered.",
                                              retrieved_contexts=evaluation_data["contexts"][0])
    print(f"Context Precision Score: {cp_score.value} Reason : {cp_score.reason}")
    answer_relevancy = AnswerRelevancy(llm=llm, embeddings=embedding_factory("openai", "mxbai-embed-large", client=client))
    answer_relevancy_score = await answer_relevancy.ascore(user_input=evaluation_data["question"][0],
                                                           response=evaluation_data["answer"][0])
    print(f"Answer Relevancy Score: {answer_relevancy_score.value}\n reason {answer_relevancy_score.reason}")
    # NumericMetric to get default score between 0 and 1
    metric = NumericMetric(
        name="faithfulness",
        prompt="Measure the trust that the response is generated based on the documents only and no outside data. Give a score between 0.0 to 1.0. Response {answer} Source Documents {contexts}",
        allowed_values=(0.0, 1.0)
    )
    result = await metric.ascore(llm=llm,
                           answer=evaluation_data["answer"][0], contexts=evaluation_data["contexts"][0])
    print(f"Faithfulness score from Numeric metric : {result} \n reason {result.reason}")

def deepeval_evaluation():
    model = OllamaModel(model="llama3.2")
    test_case = LLMTestCase(
        input=evaluation_data["question"][0],
        actual_output=evaluation_data["answer"][0],
        context=evaluation_data["contexts"][0],
        retrieval_context=evaluation_data["contexts"][0],
        expected_output="The pepperoni pizza is delicious. The pieces of pepperoni are spread well and looks good. It takes around 30 minutes for the pizza to get delivered."
    )
    evaluate([test_case], metrics = [FaithfulnessMetric(model=model), HallucinationMetric(model=model), ContextualRecallMetric(model=model), ContextualPrecisionMetric(model=model)])


if evaluation_data["ground_truth"]:
    # Old way of calculating metrics - Soon to be deprecated
    # evaluation_dataset = Dataset.from_dict(evaluation_data)
    # eval_result = evaluate(evaluation_dataset,
    #                        metrics=[_faithfulness, _answer_relevancy, _answer_correctness, _context_precision, _context_recall],
    #                        llm=LangchainLLMWrapper(model), embeddings=LangchainEmbeddingsWrapper(embeddings))
    # print(eval_result)
    # df = eval_result.to_pandas()
    # print(df)
    asyncio.run(evaluate_response())
    deepeval_evaluation()

# if __name__ == "__main__":


