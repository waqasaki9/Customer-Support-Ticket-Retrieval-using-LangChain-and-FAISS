from customer_support_rag import get_chain

chain = get_chain()
question = "What are the most common issues reported?"
result = chain.invoke({"input": question})
print(result["answer"])
