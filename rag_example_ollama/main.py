import asyncio

from envs.venv.Lib.random import sample
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper

from vector import retriever, embeddings
from ragas.dataset_schema import SingleTurnSample
from datasets import Dataset
from ragas.llms import llm_factory
from openai import AsyncOpenAI, OpenAI
from ragas.metrics import NumericMetric
from ragas.metrics.collections import Faithfulness, ContextPrecision
# from ragas.metrics import Faithfulness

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
    print(f"Context Precision Score: {cp_score.value}")
    metric = NumericMetric(
        name="faithfulness",
        prompt="Measure the trust that the response is generated based on the documents only and no outside data. Give a score between 0.0 to 1.0. Response {answer} Source Documents {contexts}"
    )
    result = await metric.ascore(llm=llm,
                           answer=evaluation_data["answer"][0], contexts=evaluation_data["contexts"][0])
    print(f"Faithfullness score from Numeric metric : {result}")


if evaluation_data["ground_truth"]:
    # Old way of calculating metrics - Soon to be deprecated
    # evaluation_dataset = Dataset.from_dict(evaluation_data)
    # eval_result = evaluate(evaluation_dataset,
    #                        metrics=[_faithfulness, _answer_relevancy, _answer_correctness, _context_precision, _context_recall],
    #                        llm=LangchainLLMWrapper(model), embeddings=LangchainEmbeddingsWrapper(embeddings))
    # print(eval_result)
    # df = eval_result.to_pandas()
    # print(df)
    # NumericMetric to get default score between 0 and 1
    asyncio.run(evaluate_response())

# if __name__ == "__main__":


