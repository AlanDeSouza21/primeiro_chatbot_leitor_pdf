from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate

# Importa função para carregar variáveis do arquivo .env
from dotenv import load_dotenv

# Biblioteca para acessar variáveis de ambiente do sistema
import os

# Carrega as variáveis do arquivo .env para o ambiente
load_dotenv()

# FUNÇÃO: CRIAR VECTORSTORE
# Essa função recebe uma lista de textos (chunks) e transforma esses textos em vetores numéricos, armazenando-os em um banco vetorial (FAISS).
def create_vectorstore(chunks):
    # Cria o modelo de embeddings (transforma texto em números)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
        # Esse modelo converte frases em vetores (embeddings)
    )

    # Cria o banco vetorial FAISS a partir dos textos
    vectorstore = FAISS.from_texts(
        texts=chunks, # lista de textos
        embedding=embeddings # modelo que transforma texto em vetor
    )

    # Retorna o banco vetorial criado
    return vectorstore


# PIPELINE DO MODELO (LLM) Cria um pipeline de geração de texto usando Hugging Face
pipe = pipeline(
    "text-generation", # tipo de tarefa: geração de texto
    model="Qwen/Qwen3-0.6B", # modelo que será usado
    max_new_tokens=80, # limite máximo de tokens na resposta
    temperature=0.2, # controla criatividade (baixo = mais preciso)
    repetition_penalty=1.2, # evita repetição de palavras
    return_full_text=False # retorna só a resposta, não o prompt completo
)

# FUNÇÃO: CRIAR CADEIA DE CONVERSAÇÃO (CHAT)
# Essa função cria o chatbot completo, conectando: modelo de linguagem (LLM); memória da conversa; buscador de contexto (retriever)
def create_conversation_chain(vectorstore):


    # Converte o pipeline do Hugging Face para formato compatível com LangChain
    llm = HuggingFacePipeline(pipeline=pipe)


    # Cria memória para armazenar histórico da conversa
    memory = ConversationBufferMemory(
        memory_key="chat_history", # nome da variável onde o histórico será salvo
        return_messages=True # retorna mensagens no formato estruturado
    )


    # Cria um "buscador" que procura informações relevantes no vectorstore
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 3} # busca os 3 trechos mais relevantes
    )

    # TEMPLATE DO PROMPT Define como o modelo deve responder
    template = """
    Responda em português.

    Dê apenas UMA resposta curta (máximo 30 palavras).
    Não repita.
    Não gere múltiplas respostas.

    Contexto:
    {context}

    Pergunta:
    {question}

    Resposta:
    """

    # Cria um template de prompt com variáveis dinâmicas
    prompt = PromptTemplate(
        template=template, # texto do prompt
        input_variables=["context", "question"] # variáveis que serão substituídas
    )


    # CRIA A CADEIA DE CONVERSAÇÃO COMPLETA
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm, # modelo de linguagem
        retriever=retriever, # buscador de contexto
        memory=memory, # memória da conversa

        # Define que o prompt personalizado será usado
        combine_docs_chain_kwargs={"prompt": prompt}
    )


    # Retorna o chatbot pronto
    return conversation_chain