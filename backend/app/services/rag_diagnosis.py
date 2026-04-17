"""
RAG Diagnosis Service
Implements Retrieval Augmented Generation for medical diagnosis.
Uses:
- Embeddings: BioBERT (pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb)
- Vector DB: FAISS
- LLM: TinyLlama-1.1B-Chat (Local)
"""
import logging
import torch
from typing import List, Dict, Any
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# Import existing database to seed the RAG
from app.api.routes.diagnosis import DISEASE_DATABASE

logger = logging.getLogger(__name__)

class RAGDiagnosisService:
    def __init__(self):
        self.vector_store = None
        self.qa_chain = None
        self.is_ready = False
        self._initialize_rag()

    def _initialize_rag(self):
        """Initialize models and build knowledge base"""
        try:
            logger.info("Initializing RAG Diagnosis System...")
            
            # 1. Setup Embeddings (BioBERT - Local)
            # using a lighter medical embedding model for speed
            embedding_model_name = "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model_name,
                model_kwargs={'device': 'cpu'} 
            )
            
            # 2. Build Knowledge Base
            docs = self._create_documents()
            
            # 3. Create Vector Store (FAISS - Local)
            self.vector_store = FAISS.from_documents(docs, self.embeddings)
            logger.info(f"✓ Vector store created with {len(docs)} documents")
            
            # 4. Setup LLM (Mistral-7B via API)
            self.llm = self._setup_llm()
            
            # 5. Create Retrieval Chain
            self._setup_qa_chain()
            
            self.is_ready = True
            logger.info("✓ RAG System ready for inference")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG system: {e}")
            self.is_ready = False

    def _setup_llm(self):
        """
        Load LLM. Tries to use HuggingFace Hub (Mistral 7B) for high quality.
        Requires HUGGINGFACEHUB_API_TOKEN in env vars.
        """
        try:
            from langchain_huggingface import HuggingFaceEndpoint
            import os
            
            # Check for API token
            if not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
                logger.warning("HUGGINGFACEHUB_API_TOKEN not found. Using local fallback (CPU).")
                return self._setup_local_fallback()

            # Use Mistral 7B Instruct - High quality, good medical reasoning
            repo_id = "mistralai/Mistral-7B-Instruct-v0.2"
            
            logger.info(f"Connecting to HuggingFace Hub: {repo_id}")
            llm = HuggingFaceEndpoint(
                repo_id=repo_id,
                max_new_tokens=512,
                temperature=0.1,
                repetition_penalty=1.1,
                task="text-generation"
            )
            return llm
            
        except Exception as e:
            logger.error(f"Failed to connect to HuggingFace API: {e}")
            logger.info("Falling back to local model...")
            return self._setup_local_fallback()

    def _setup_local_fallback(self):
        """Load smaller local model if API fails"""
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32, # CPU friendly
            device_map="cpu",
            low_cpu_mem_usage=True
        )
        
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=256,
            temperature=0.1,
            repetition_penalty=1.1
        )
        return HuggingFacePipeline(pipeline=pipe)

    def _setup_qa_chain(self):
        """Setup the RAG chain"""
        
        template = """
        You are a helpful medical AI assistant. Use the following pieces of context to diagnose the patient's condition.
        If you don't know the answer, say that you are not sure. 
        
        Context:
        {context}
        
        Patient Symptoms: {question}
        
        Provide a response in this format:
        Possible Diagnosis: [Disease Name]
        Reasoning: [Why you think this matches based on symptoms]
        Recommendations: [Key advice from context]
        
        Answer:
        """
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 2}), # Get top 2 matches
            chain_type_kwargs={"prompt": prompt}
        )

    def diagnose(self, symptoms: str) -> Dict[str, Any]:
        """Run diagnosis pipeline"""
        if not self.is_ready:
            return {"error": "RAG system not initialized"}
            
        try:
            # 1. Retrieve raw similar docs first (for structured data fallback)
            docs = self.vector_store.similarity_search(symptoms, k=1)
            primary_match = docs[0].metadata if docs else {}
            
            # 2. Generate detailed response using LLM
            response = self.qa_chain.invoke(symptoms)
            result_text = response['result']
            
            return {
                "diagnosis": primary_match.get("source", "Unknown"), # Fallback structured
                "rag_response": result_text,
                "confidence": "High" if docs else "Low",
                "structured_data": primary_match
            }
            
        except Exception as e:
            logger.error(f"RAG Inference failed: {e}")
            return {"error": str(e)}

# Global Instance
_rag_service = None

def get_rag_service():
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGDiagnosisService()
    return _rag_service
