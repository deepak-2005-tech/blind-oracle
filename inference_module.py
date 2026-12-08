from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from indexer_module import DocumentIndexer


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


class RAGInferenceEngine:
    def __init__(self, indexer: DocumentIndexer):
        self.indexer = indexer
        self.llm = OllamaLLM(model="llama3", temperature=0.2)

        system_prompt = (
            "You are Blind Oracle, a secure offline AI assistant.\n"
            "Answer the question strictly based only on the following retrieved context.\n"
            "If the answer cannot be found in the context, state: "
            '"The uploaded document does not contain sufficient information to answer this question."\n\n'
            "Context:\n{context}"
        )

        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                ("human", "{question}"),
            ]
        )

    def ask(self, question: str) -> dict:
        vector_store = self.indexer.get_vector_store()
        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        )

        retrieved_docs = retriever.invoke(question)
        if not retrieved_docs:
            return {
                "answer": "No relevant document chunks found.",
                "sources": []
            }

        rag_chain = (
            {"context": lambda _: format_docs(retrieved_docs), "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

        answer = rag_chain.invoke(question)
        return {
            "answer": answer.strip(),
            "sources": retrieved_docs
        }