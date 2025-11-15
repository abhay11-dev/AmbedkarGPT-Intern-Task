"""
Dr. B.R. Ambedkar Speech Q&A System
A simple command-line RAG (Retrieval Augmented Generation) system
that answers questions based on Dr. Ambedkar's speech text.

Updated version with fixed imports for langchain-community
Author: Vishvena Innovation Associate
Date: November 2025
"""

import os
import sys
from pathlib import Path

# Updated imports using langchain-community
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class AmbedkarQASystem:
    """Main class for the Q&A system"""
    
    def __init__(self, speech_file='speech.txt', persist_dir='./chroma_db'):
        self.speech_file = speech_file
        self.persist_dir = persist_dir
        self.embeddings = None
        self.vector_store = None
        self.qa_chain = None
        
    def check_prerequisites(self):
        """Check if all prerequisites are met before running the system."""
        print("="*70)
        print("🚀 INITIALIZING RAG Q&A SYSTEM")
        print("="*70)
        
        # Check if speech.txt exists
        if not os.path.exists(self.speech_file):
            print(f"❌ Error: '{self.speech_file}' file not found in the current directory.")
            print("Please ensure the speech.txt file is in the same directory as main.py")
            sys.exit(1)
        
        # Check if Ollama is accessible
        try:
            print("🔍 Checking Ollama connection...")
            test_llm = Ollama(model="mistral")
            print("✅ Ollama connection successful")
            return True
        except Exception as e:
            print("❌ Error: Could not connect to Ollama.")
            print("Please ensure Ollama is installed and the Mistral model is pulled.")
            print("\nTo fix this:")
            print("1. Install Ollama from: https://ollama.ai/download")
            print("2. Run: ollama pull mistral")
            print(f"\nError details: {e}")
            sys.exit(1)
    
    def load_and_process_documents(self):
        """Load the text document and split it into manageable chunks."""
        
        # Check if vector store already exists
        if os.path.exists(self.persist_dir):
            print("📦 Existing vector store found. Loading...")
            self.load_existing_vector_store()
            return
        
        print("📝 No existing vector store found. Creating new one...")
        print("📄 Loading speech document...")
        
        # Load the text file using LangChain's TextLoader
        loader = TextLoader(self.speech_file, encoding='utf-8')
        documents = loader.load()
        
        print(f"✓ Loaded {len(documents)} document(s)")
        
        # Split the text into smaller chunks for better retrieval
        print("✂️  Splitting document into chunks...")
        text_splitter = CharacterTextSplitter(
            chunk_size=500,  # Increased for better context
            chunk_overlap=100,  # More overlap for continuity
            separator=". "
        )
        
        chunks = text_splitter.split_documents(documents)
        print(f"✓ Created {len(chunks)} text chunks")
        
        # Create embeddings and vector store
        self.create_vector_store(chunks)
    
    def create_vector_store(self, chunks):
        """Create embeddings for document chunks and store them in ChromaDB."""
        print("🤖 Creating embeddings (this may take a moment on first run)...")
        
        try:
            # Initialize HuggingFace embeddings with sentence-transformers model
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}  # Use CPU for compatibility
            )
            
            print("✓ Embedding model loaded: sentence-transformers/all-MiniLM-L6-v2")
            
            # Create a local Chroma vector store
            print("💾 Storing embeddings in ChromaDB...")
            self.vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.persist_dir
            )
            
            print(f"✓ Vector store created and saved to {self.persist_dir}")
            
        except Exception as e:
            print(f"\n❌ Error creating embeddings: {e}")
            print("\nTroubleshooting steps:")
            print("1. Ensure you have stable internet for first-time model download")
            print("2. Try reinstalling: pip install --upgrade sentence-transformers")
            print("3. Check Python version (3.8+ required)")
            sys.exit(1)
    
    def load_existing_vector_store(self):
        """Load existing vector store from disk."""
        try:
            self.embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'}
            )
            
            self.vector_store = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=self.embeddings
            )
            
            print("✓ Existing vector store loaded successfully")
            
        except Exception as e:
            print(f"❌ Error loading vector store: {e}")
            print("Deleting corrupted vector store and recreating...")
            import shutil
            shutil.rmtree(self.persist_dir)
            self.load_and_process_documents()
    
    def setup_qa_chain(self):
        """Set up the RetrievalQA chain with Ollama LLM."""
        print("🔗 Setting up QA chain with Ollama (Mistral 7B)...")
        
        try:
            # Initialize Ollama with Mistral model
            llm = Ollama(
                model="mistral",
                temperature=0.3  # Lower temperature for more focused answers
            )
            
            # Create a custom prompt template for better answers
            prompt_template = """You are an AI assistant answering questions about Dr. B.R. Ambedkar's speech on caste and social reform.

Use the following pieces of context from the speech to answer the question at the end. 
If you cannot find the answer in the context, say "I cannot find that information in the provided speech."

Context:
{context}

Question: {question}

Answer (based only on the speech above):"""
            
            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
            
            # Create the retrieval QA chain
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=self.vector_store.as_retriever(
                    search_kwargs={"k": 3}  # Retrieve top 3 most relevant chunks
                ),
                return_source_documents=True,
                chain_type_kwargs={"prompt": PROMPT}
            )
            
            print("✓ QA chain ready!")
            
        except Exception as e:
            print(f"❌ Error setting up QA chain: {e}")
            print("\nPlease ensure Ollama is running and Mistral model is available.")
            print("Run: ollama pull mistral")
            sys.exit(1)
    
    def run_interactive_qa(self):
        """Run an interactive command-line Q&A session."""
        print("\n" + "="*70)
        print("🎓 Dr. B.R. Ambedkar Speech Q&A System")
        print("="*70)
        print("\nAsk questions about the speech. Type 'exit', 'quit', or 'q' to stop.")
        print("Type 'help' for sample questions.\n")
        
        sample_questions = [
            "What is the real remedy according to Ambedkar?",
            "What does Ambedkar say about the shastras?",
            "How does Ambedkar compare social reform to gardening?",
            "What is the real enemy according to the speech?",
            "Can caste be eliminated while believing in the shastras?"
        ]
        
        while True:
            try:
                # Get user input
                question = input("\n💬 Your Question: ").strip()
                
                # Check for exit commands
                if question.lower() in ['exit', 'quit', 'q']:
                    print("\n👋 Thank you for using the Q&A system. Goodbye!")
                    break
                
                # Show help
                if question.lower() == 'help':
                    print("\n📝 Sample Questions:")
                    for i, q in enumerate(sample_questions, 1):
                        print(f"   {i}. {q}")
                    continue
                
                # Skip empty questions
                if not question:
                    print("⚠️  Please enter a question.")
                    continue
                
                # Process the question
                print("\n🔍 Searching for relevant information...")
                result = self.qa_chain({"query": question})
                
                # Display the answer
                print("\n" + "-"*70)
                print("📖 Answer:")
                print("-"*70)
                print(result['result'])
                
                # Optionally show source documents
                if result.get('source_documents'):
                    print("\n" + "-"*70)
                    print("📚 Relevant Context Used:")
                    print("-"*70)
                    for i, doc in enumerate(result['source_documents'], 1):
                        content = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                        print(f"\n[Context {i}] {content}")
                
            except KeyboardInterrupt:
                print("\n\n👋 Interrupted. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error occurred: {e}")
                print("Please try asking your question differently.")


def main():
    """Main function to orchestrate the Q&A system."""
    
    # Create system instance
    qa_system = AmbedkarQASystem()
    
    # Check prerequisites
    qa_system.check_prerequisites()
    
    # Load and process documents (or load existing vector store)
    qa_system.load_and_process_documents()
    
    # Set up the QA chain
    qa_system.setup_qa_chain()
    
    # Run interactive Q&A
    qa_system.run_interactive_qa()


if __name__ == "__main__":
    main()