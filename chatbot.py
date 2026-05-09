# Import the os module.
# This is often used for working with environment variables, file paths,
# and operating system features.
import os

# Import pandas.
# Pandas is used to read and work with CSV files in table/dataframe format.
import pandas as pd

# Import load_dotenv.
# This loads secret keys, such as your OpenAI API key, from a .env file.
from dotenv import load_dotenv

# Import LangChain classes for OpenAI chat models and embeddings.
# ChatOpenAI is the language model used to generate answers.
# OpenAIEmbeddings turns text into numerical vectors that can be searched.
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Import Chroma.
# Chroma is a vector database used to store and search embedded documents.
from langchain_chroma import Chroma

# Import Document.
# A Document is LangChain's format for storing text plus metadata.
from langchain.schema import Document

# Import RetrievalQA.
# RetrievalQA creates a question-answering chain that first retrieves relevant
# documents, then uses the LLM to answer based on those documents.
from langchain.chains import RetrievalQA


# Load environment variables from the .env file.
# Example: OPENAI_API_KEY=your_api_key_here
load_dotenv()


def load_faq_data(csv_path):
    """
    Loads FAQ data from a CSV file and converts each row into a LangChain Document.

    Parameters:
        csv_path (str): The path to the CSV file containing FAQ data.

    Returns:
        documents (list): A list of LangChain Document objects.
        df (DataFrame): The original pandas DataFrame loaded from the CSV file.
    """

    # Read the CSV file into a pandas DataFrame.
    # The CSV is expected to have at least two columns:
    # "question" and "answer".
    df = pd.read_csv(csv_path)

    # Create an empty list to store LangChain Document objects.
    documents = []

    # Loop through each row in the DataFrame.
    # The underscore _ means we are ignoring the row index.
    for _, row in df.iterrows():

        # Combine the question and answer into one text block.
        # This is the text that will be embedded and stored in the vector database.
        content = f"Question: {row['question']}\nAnswer: {row['answer']}"

        # Create metadata for the document.
        # Metadata stores extra information about the text.
        # If the CSV has a "source" column, use it.
        # Otherwise, use "FAQ dataset" as the default source.
        metadata = {"source": row.get("source", "FAQ dataset")}

        # Create a LangChain Document using the FAQ text and metadata.
        # page_content holds the main text.
        # metadata holds extra information about where the text came from.
        documents.append(Document(page_content=content, metadata=metadata))

    # Return both the processed documents and the original DataFrame.
    return documents, df


def build_vector_database(documents):
    """
    Builds a vector database from the FAQ documents.

    A vector database stores text as embeddings, which are numerical
    representations of meaning. This allows the chatbot to search for
    FAQ entries that are semantically similar to the user's question.

    Parameters:
        documents (list): A list of LangChain Document objects.

    Returns:
        vector_db: A Chroma vector database containing the embedded documents.
    """

    # Create an OpenAI embeddings object.
    # This object converts text into vectors.
    embeddings = OpenAIEmbeddings()

    # Create a Chroma vector database from the documents.
    # Each document is converted into an embedding and stored.
    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="faq_chatbot"
    )

    # Return the completed vector database.
    return vector_db


def create_chatbot(vector_db):
    """
    Creates the chatbot question-answering chain.

    This function connects three main parts:
    1. The language model, which generates responses.
    2. The retriever, which searches the vector database.
    3. The RetrievalQA chain, which combines retrieval and answering.

    Parameters:
        vector_db: The Chroma vector database containing FAQ documents.

    Returns:
        qa_chain: A RetrievalQA chatbot chain that can answer user questions.
    """

    # Create the chat model.
    # model="gpt-4o-mini" tells LangChain which OpenAI model to use.
    # temperature=0 makes the answers more consistent and less random.
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # Convert the vector database into a retriever.
    # A retriever searches the database for documents related to the user's question.
    # k=3 means it will return the top 3 most relevant documents.
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    # Create a RetrievalQA chain.
    # This chain retrieves relevant documents and gives them to the LLM.
    # chain_type="stuff" means all retrieved documents are placed into the prompt together.
    # return_source_documents=True means the result will include the documents used.
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=True
    )

    # Return the chatbot chain.
    return qa_chain


def main():
    """
    Main function that runs the FAQ chatbot program.

    This function:
    1. Loads FAQ data from the CSV file.
    2. Builds the vector database.
    3. Creates the chatbot.
    4. Starts a loop where the user can ask questions.
    """

    # Load FAQ data from the CSV file.
    # The CSV file should be in the same folder as this Python file,
    # unless a full file path is provided.
    documents, df = load_faq_data("appliances_faq.csv")

    # Build the Chroma vector database from the FAQ documents.
    vector_db = build_vector_database(documents)

    # Create the chatbot using the vector database.
    chatbot = create_chatbot(vector_db)

    # Print a welcome message for the user.
    print("Frank's Appliance FAQ Bot")
    print("Ask a question about appliances. Type 'exit' to quit.\n")

    # Start an infinite loop so the user can keep asking questions.
    while True:

        # Ask the user to type a question.
        question = input("You: ")

        # Check whether the user wants to stop the program.
        # .lower() makes the input lowercase so "Exit", "EXIT",
        # and "exit" are treated the same.
        if question.lower() in ["exit", "quit"]:
            print("Bot: Goodbye!")
            break

        # Send the user's question to the chatbot.
        # The chatbot searches the vector database and generates an answer.
        result = chatbot.invoke({"query": question})

        # Print the chatbot's answer.
        print("\nBot:", result["result"])

        # Print the sources that were used to answer the question.
        print("\nSources used:")

        # Loop through each source document returned by the chatbot.
        for doc in result["source_documents"]:

            # Print the source metadata.
            # If no source is found, use "FAQ dataset" as the default.
            print("-", doc.metadata.get("source", "FAQ dataset"))

        # Print a blank line to make the output easier to read.
        print()


# This checks whether this Python file is being run directly.
# If it is, the main() function starts.
# If this file is imported into another Python file, main() will not run automatically.
if __name__ == "__main__":
    main()