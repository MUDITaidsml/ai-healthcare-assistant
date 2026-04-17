import os
import logging
from typing import List, Dict, Optional
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEndpoint
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.docstore.document import Document
from app.api.routes.diagnosis import DISEASE_DATABASE

logger = logging.getLogger(__name__)

class RAGEngine:
    """
    Retrieval-Augmented Generation (RAG) Engine for Medical Diagnosis.
    Uses BioBERT for embeddings and a free LLM (via HuggingFace) for generation.
    """
    
    def __init__(self, 
                 embedding_model_name: str = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb",
                 llm_repo_id: str = "HuggingFaceH4/zephyr-7b-beta",
                 persist_directory: str = "./data/chroma_db"):
        
        self.embedding_model_name = embedding_model_name
        self.llm_repo_id = llm_repo_id
        self.persist_directory = persist_directory
        self.vector_store = None
        self.qa_chain = None
        
        # Initialize components
        self._initialize_embeddings()
        self._initialize_vector_store()
        self._initialize_llm()
        
    def _initialize_embeddings(self):
        """Initialize BioBERT embeddings"""
        try:
            logger.info(f"Loading embedding model: {self.embedding_model_name}")
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model_name,
                model_kwargs={'device': 'cpu'}, # Use 'cuda' if GPU available
                encode_kwargs={'normalize_embeddings': True}
            )
        except Exception as e:
            logger.error(f"Failed to load embeddings: {e}")
            raise e

    def _initialize_vector_store(self):
        """Initialize ChromaDB and ingest disease data if empty"""
        try:
            logger.info("Initializing Vector Store...")
            
            # Convert DISEASE_DATABASE to Documents
            documents = []
            for disease, info in DISEASE_DATABASE.items():
                content = f"Disease: {disease}\n"
                content += f"Symptoms: {', '.join(info['symptoms'])}\n"
                content += f"Description: {info['description']}\n"
                content += f"Severity: {info['severity']}\n"
                content += f"Speciality: {info['speciality']}\n"
                content += f"Recommendations: {', '.join(info['recommendations'])}\n"
                
                metadata = {
                    "disease": disease,
                    "severity": info['severity'],
                    "speciality": info['speciality']
                }
                
                documents.append(Document(page_content=content, metadata=metadata))
            
            # Create or load vector store
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=self.persist_directory,
                collection_name="disease_knowledge_base"
            )
            logger.info(f"Vector Store initialized with {len(documents)} documents.")
            
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            # Fallback to non-persistent if disk issue
            self.vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                collection_name="disease_knowledge_base_memory"
            )

    def _initialize_llm(self):
        """Initialize LLM via HuggingFace Endpoint"""
        try:
            api_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
            if not api_token:
                logger.warning("HUGGINGFACEHUB_API_TOKEN not found. RAG generation might fail or require local fallback.")
            
            self.llm = HuggingFaceEndpoint(
                repo_id=self.llm_repo_id,
                task="text-generation",
                max_new_tokens=512,
                top_k=50,
                temperature=0.1,
                repetition_penalty=1.1,
                huggingfacehub_api_token=api_token
            )
            
            # Create QA Chain
            prompt_template = """
            You are an expert medical AI assistant. Use the following pieces of context to diagnose the patient's condition.
            
            Context: {context}
            
            Patient's Complaint: {question}
            
            Provide a structured response in JSON format with the following keys:
            - diagnosis: The most likely disease based on context.
            - confidence: High, Medium, or Low based on symptom match.
            - reasoning: Brief explanation of why this diagnosis fits.
            - recommendations: List of actionable advice.
            
            If you don't know the answer, just say that you don't know, don't try to make up an answer.
            
            Answer:
            """
            
            PROMPT = PromptTemplate(
                template=prompt_template, input_variables=["context", "question"]
            )
            
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vector_store.as_retriever(search_kwargs={"k": 3}),
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            logger.info("RAG QA Chain initialized successfully.")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            self.qa_chain = None

    def get_diagnosis(self, problem: str, symptoms: str) -> Dict:
        """
        Get diagnosis using RAG pipeline.
        """
        query = f"Patient complains of: {problem}. Symptoms observed: {symptoms}"
        
        if not self.qa_chain:
            return {"error": "RAG engine not fully initialized"}
            
        try:
            result = self.qa_chain.invoke({"query": query})
            response_text = result['result']
            source_docs = result['source_documents']
            
            # Parse the LLM response (assuming it tries to output JSON-like structure or text)
            # For robustness, we might need a parser, but let's return the raw text and best match metadata for now
            
            best_match_doc = source_docs[0] if source_docs else None
            best_disease = best_match_doc.metadata['disease'] if best_match_doc else "Unknown"
            
            return {
                "rag_response": response_text,
                "retrieved_disease": best_disease,
                "source_documents": [doc.page_content for doc in source_docs]
            }
            
        except Exception as e:
            logger.error(f"Error during RAG generation: {e}")
            return {"error": str(e)}

# Global instance
_rag_engine_instance = None

def get_rag_engine() -> RAGEngine:
    global _rag_engine_instance
    if _rag_engine_instance is None:
        _rag_engine_instance = RAGEngine()
    return _rag_engine_instance
