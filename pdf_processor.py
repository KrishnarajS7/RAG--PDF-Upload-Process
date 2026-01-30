import os
import uuid
import base64
import tempfile
from typing import List, Dict, Any, Union, BinaryIO
from IPython.display import Image, display
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings

# Import necessary libraries
from unstructured.partition.pdf import partition_pdf
from langchain.schema.document import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from qdrant_client import QdrantClient
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from dotenv import load_dotenv

class PDFProcessor:
    """
    A class for processing PDFs with text, tables, and images and storing them in a vector database.
    Handles files from filesystem or direct file uploads from endpoints.
    """
    
    def __init__(
        self, 
        output_path="./content/",
        qdrant_url=None, 
        qdrant_api_key=None, 
        collection_name="my_documents",
        groq_api_key=None,
        google_api_key=None
    ):
        """
        Initialize the PDF processor with the specified parameters.
        
        Args:
            output_path: Directory to store output files
            qdrant_url: URL for Qdrant service
            qdrant_api_key: API key for Qdrant
            collection_name: Name of the collection in Qdrant
            groq_api_key: API key for Groq (needed for summarization)
            google_api_key: API key for Google Generative AI (needed for image analysis)
        """
        load_dotenv()  # Load environment variables from .env file

        self.output_path = output_path
        os.makedirs(output_path, exist_ok=True)
        # Set API keys
        google_api_key =  os.getenv("GOOGLE_API_KEY")
        groq_api_key =  os.getenv("GROQ_API_KEY")
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key =  os.getenv("QDRANT_API_KEY")
        # Set API keys in environment for libraries that read directly from os.environ
        if google_api_key:
            os.environ["GOOGLE_API_KEY"] = google_api_key
        if groq_api_key:
            os.environ["GROQ_API_KEY"] = groq_api_key
        if qdrant_api_key:
            os.environ["QDRANT_API_KEY"] = qdrant_api_key
        # Initialize Qdrant client
        self.qdrant_client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key,
        )
        self.collection_name = collection_name

        # Create a custom embedding function
        self.embedding_function = FastEmbedEmbeddings(
            # model_name="BAAI/bge-small-en-v1.5",
            model_name="BAAI/bge-large-en-v1.5",
            batch_size=256
        )
            
        # Initialize LLM models with explicit API keys
        self.text_llm = ChatGroq(
            temperature=0, 
            model="llama3-70b-8192",
            api_key=groq_api_key,
        )
        self.vision_llm = ChatGoogleGenerativeAI(
            temperature=0,
            model="gemini-2.0-flash",  # Gemini model with multimodal capabilities
            google_api_key=google_api_key,
        )
            
        # Initialize vector store
        self.setup_vector_store()
        self.doc_mapping = {}  # Map IDs to original documents
        
        # Initialize data containers
        self.texts = []
        self.tables = []
        self.images = []
        self.text_summaries = []
        self.table_summaries = []
        self.image_summaries = []

    def setup_vector_store(self):
        """Set up Qdrant vector store for hybrid search (dense + sparse vectors)"""
        try:
            # Check if collection exists, create if it doesn't
            collections = self.qdrant_client.get_collections()
            collection_names = [collection.name for collection in collections.collections]
            
            print(f"Available collections: {collection_names}")
            
            if self.collection_name not in collection_names:
                print(f"Creating new collection: {self.collection_name}")
                # Create collection with both dense and sparse vector configurations
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        # Dense vectors (for the embedding model)
                        "dense": {
                            "size": 1024,  # Dimension for bge-large-en-v1.5 model
                            "distance": "Cosine",
                        }
                    },
                    # Enable sparse vectors for hybrid search
                    sparse_vectors_config={
                        "sparse": {}
                    }
                )
                print(f"Created new collection with hybrid search: {self.collection_name}")
            else:
                print(f"Using existing collection: {self.collection_name}")
            
            # Initialize QdrantVectorStore for hybrid search
            self.vectorstore = QdrantVectorStore(
                client=self.qdrant_client,
                collection_name=self.collection_name,
                embedding=self.embedding_function,
                retrieval_mode=RetrievalMode.HYBRID,
                sparse_embedding=FastEmbedSparse(),
                vector_name="dense",               
                sparse_vector_name="sparse"   
            )
            print(f"QdrantVectorStore successfully initialized for collection: {self.collection_name}")
        except Exception as e:
            print(f"Error in setup_vector_store: {str(e)}")
            # Try to use basic creation method as fallback
            try:
                print("Attempting fallback collection creation...")
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        "dense": {
                            "size": 1024,
                            "distance": "Cosine",
                        }
                    }
                )
                # Initialize with basic configuration
                self.vectorstore = QdrantVectorStore(
                    client=self.qdrant_client,
                    collection_name=self.collection_name,
                    embedding=self.embedding_function
                )
                print("Fallback collection creation successful")
            except Exception as e2:
                print(f"Fallback creation also failed: {str(e2)}")
                raise
    def process_pdf(self, pdf_path, chunking_strategy="by_title", max_characters=10000):
        """
        Process a PDF file from disk to extract text, tables, and images.
        
        Args:
            pdf_path: Path to the PDF file
            chunking_strategy: Strategy for chunking text ("by_title" or "basic")
            max_characters: Maximum number of characters per chunk
            
        Returns:
            Self for method chaining
        """
        file_path = pdf_path if os.path.isabs(pdf_path) else os.path.join(self.output_path, pdf_path)
        
        # Check if file exists
        if not os.path.exists(file_path):
            print(f"Error: The file {file_path} does not exist")
            return self
            
        try:
            # Extract content from PDF
            chunks = partition_pdf(
                filename=file_path,
                infer_table_structure=True,
                strategy="hi_res",
                extract_image_block_types=["Image","Table"],
                extract_image_block_to_payload=True,
                chunking_strategy=chunking_strategy,
                max_characters=max_characters,
                combine_text_under_n_chars=1000,
                new_after_n_chars=5000,
            )
            
            # Process the extracted chunks
            self._process_chunks(chunks)
            
        except Exception as e:
            print(f"Error processing PDF: {str(e)}")
            
        return self
        
    def process_uploaded_pdf(self, file_object, filename, chunking_strategy="by_title", max_characters=10000):
        """
        Process a PDF file from an uploaded file object (like from a FastAPI or Flask endpoint).
        
        Args:
            file_object: File-like object containing the PDF data
            filename: Original filename (for reference)
            chunking_strategy: Strategy for chunking text
            max_characters: Maximum number of characters per chunk
            
        Returns:
            Self for method chaining
        """
        # Create a temporary file to process the uploaded PDF
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
            try:
                # Write the uploaded file content to the temporary file
                if hasattr(file_object, 'file'):  # For FastAPI UploadFile
                    temp_file.write(file_object.file.read())
                elif hasattr(file_object, 'read'):  # For file-like objects
                    temp_file.write(file_object.read())
                else:
                    # Handle bytes directly
                    temp_file.write(file_object)
                
                temp_file.flush()
                temp_file_path = temp_file.name
                
            except Exception as e:
                print(f"Error writing temporary file: {str(e)}")
                return self
                
        try:
            # Process the temporary file
            chunks = partition_pdf(
                filename=temp_file_path,
                infer_table_structure=True,
                strategy="hi_res",
                extract_image_block_types=["Image","Table"],
                extract_image_block_to_payload=True,
                chunking_strategy=chunking_strategy,
                max_characters=max_characters,
                combine_text_under_n_chars=1000,
                new_after_n_chars=5000,
            )
            
            # Process the extracted chunks
            self._process_chunks(chunks)
            
        except Exception as e:
            print(f"Error processing uploaded PDF: {str(e)}")
        
        finally:
            # Clean up the temporary file
            try:
                os.unlink(temp_file_path)
            except Exception as e:
                print(f"Error removing temporary file: {str(e)}")
                
        return self
    
    def _process_chunks(self, chunks):
        """
        Process extracted chunks from PDF.
        
        Args:
            chunks: List of document elements from partition_pdf
        """
        # Separate chunks by type
        self.tables = []
        self.texts = []
        
        for chunk in chunks:
            print("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
            print(str(type(chunk)))
            if "Table" in str(type(chunk)):
                self.tables.append(chunk)
            if "CompositeElement" in str(type((chunk))):
                self.texts.append(chunk)
                
        # Extract images from CompositeElements
        self.images = self._get_images_base64(chunks)
        
        print(f"Extracted {len(self.texts)} text chunks, {len(self.tables)} tables, and {len(self.images)} images")

    def _get_images_base64(self, chunks):
        """Extract base64-encoded images from chunks"""
        images_b64 = []
        for chunk in chunks:
            if "CompositeElement" in str(type(chunk)):
                if hasattr(chunk.metadata, 'orig_elements'):
                    chunk_els = chunk.metadata.orig_elements
                    for el in chunk_els:
                        if "Image" in str(type(el)) and hasattr(el.metadata, 'image_base64'):
                            images_b64.append(el.metadata.image_base64)
        return images_b64

    def display_image(self, index=0):
        """Display an image from the extracted images"""
        if index >= len(self.images):
            print(f"No image at index {index}. Only {len(self.images)} images available.")
            return
            
        image_data = base64.b64decode(self.images[index])
        display(Image(data=image_data))

    def generate_summaries(self):
        """
        Generate summaries for text, tables, and images
        
        Returns:
            Self for method chaining
        """
        # Define summarization prompt
        prompt_text = """
        You are an assistant tasked with summarizing tables and text.
        Your job is to provide a detailed yet concise summary that includes every important piece of information from the input.

        Ensure that all relevant data points, facts, and key elements are captured in the summary.

        Respond only with the summary, no additional comment.
        Do not start your message by saying "Here is a summary" or anything like that.
        Just give the summary as it is.

        Table or text chunk: {element}
        """

        summarize_prompt = ChatPromptTemplate.from_template(prompt_text)
        summarize_chain = {"element": lambda x: x} | summarize_prompt | self.text_llm | StrOutputParser()
        
        # Summarize text
        if self.texts:
            try:
                self.text_summaries = summarize_chain.batch(self.texts, {"max_concurrency": 3})
            except Exception as e:
                print(f"Error summarizing texts: {str(e)}")
                self.text_summaries = []
        
        # Summarize tables
        if self.tables:
            try:
                tables_html = [table.metadata.text_as_html for table in self.tables if hasattr(table.metadata, 'text_as_html')]
                self.table_summaries = summarize_chain.batch(tables_html, {"max_concurrency": 3})
            except Exception as e:
                print(f"Error summarizing tables: {str(e)}")
                self.table_summaries = []
        
        # Generate image descriptions
        if self.images:
            prompt_template = """
            Describe the financial chart or graph in detail. The image is part of a fund factsheet or financial report.
            
            Be specific about:
            1. The type of chart (line chart, bar chart, pie chart, etc.)
            2. The title and what financial data it's displaying
            3. The time period covered (if applicable)
            4. The numerical values shown, including any highs, lows, or trends
            5. Any comparison benchmarks included
            6. Any legends or color coding that indicates different assets or categories
            7. Any annotations or callouts highlighting specific financial events
            8. The generated description is used to compare various funds and their performance.
            For financial data visualization, precision is essential. Provide exact figures where visible.
            """
            messages = [
                (
                    "user",
                    [
                        {"type": "text", "text": prompt_template},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64,{image}"},
                        },
                    ],
                )
            ]
            
            image_prompt = ChatPromptTemplate.from_messages(messages)
            image_chain = image_prompt | self.vision_llm | StrOutputParser()
            
            self.image_summaries = []
            for i, img in enumerate(self.images):
                try:
                    summary = image_chain.invoke({"image": img})
                    self.image_summaries.append(summary)
                except Exception as e:
                    print(f"Error processing image {i}: {str(e)}")
      
        print(f"Generated {len(self.text_summaries)} text summaries, " 
              f"{len(self.table_summaries)} table summaries, and "
              f"{len(self.image_summaries)} image descriptions")
        
        return self

    def index_content(self):
        """
        Index all content in Qdrant vector store
        
        Returns:
            Self for method chaining
        """
        print("calling here")
        # Add texts (only if there are any)
        if self.texts and self.text_summaries:
            doc_ids = [str(uuid.uuid4()) for _ in self.texts]
            documents = []
            
            for i, summary in enumerate(self.text_summaries):
                doc_id = doc_ids[i]
                self.doc_mapping[doc_id] = self.texts[i]
                
                # Create document with metadata
                documents.append(
                    Document(
                        page_content=summary,
                        metadata={
                            "doc_id": doc_id,
                            "doc_type": "text",
                            "source_index": i
                        }
                    )
                )
            
            # Add documents to vector store
            try:

                self.vectorstore.add_documents(documents)
            except Exception as e:
                print(e)
            print(f"Indexed {len(documents)} texts")
        
        # Add tables (only if there are any)
        if self.tables and self.table_summaries:
            doc_ids = [str(uuid.uuid4()) for _ in self.tables]
            documents = []
            
            for i, summary in enumerate(self.table_summaries):
                doc_id = doc_ids[i]
                self.doc_mapping[doc_id] = self.tables[i]
                
                # Create document with metadata
                documents.append(
                    Document(
                        page_content=summary,
                        metadata={
                            "doc_id": doc_id,
                            "doc_type": "table",
                            "source_index": i
                        }
                    )
                )
            
            # Add documents to vector store
            self.vectorstore.add_documents(documents)
            print(f"Indexed {len(documents)} tables")
        
        # Add image summaries (only if there are any)
        if self.images and self.image_summaries:
            doc_ids = [str(uuid.uuid4()) for _ in self.images]
            documents = []
            
            for i, summary in enumerate(self.image_summaries):
                doc_id = doc_ids[i]
                self.doc_mapping[doc_id] = self.images[i]
                
                # Create document with metadata
                documents.append(
                    Document(
                        page_content=summary,
                        metadata={
                            "doc_id": doc_id,
                            "doc_type": "image",
                            "source_index": i
                        }
                    )
                )
            
            # Add documents to vector store
            self.vectorstore.add_documents(documents)
            print(f"Indexed {len(documents)} images")
        
        return self

    def process_and_index_pdf(self, pdf_path, chunking_strategy="by_title", max_characters=10000):
        """
        Convenience method to process, summarize, and index a PDF from disk in one call
        
        Args:
            pdf_path: Path to the PDF file
            chunking_strategy: Strategy for chunking text
            max_characters: Maximum characters per chunk
            
        Returns:
            Self for method chaining
        """
        return (self
                .process_pdf(pdf_path, chunking_strategy, max_characters)
                .generate_summaries()
                .index_content())
                
    def process_and_index_uploaded_pdf(self, file_object, filename, chunking_strategy="by_title", max_characters=10000):
        """
        Convenience method to process, summarize, and index an uploaded PDF in one call
        
        Args:
            file_object: File-like object containing the PDF data
            filename: Original filename (for reference)
            chunking_strategy: Strategy for chunking text
            max_characters: Maximum characters per chunk
            
        Returns:
            Self for method chaining
        """
        return (self
                .process_uploaded_pdf(file_object, filename, chunking_strategy, max_characters)
                .generate_summaries()
                .index_content())
    
