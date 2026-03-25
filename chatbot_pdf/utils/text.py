from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter

def process_files(files):
    
    text = ""

    for file in files:
        pdf = PdfReader(file) # lê o arquivo

        for page in pdf.pages: # lê as páginas
            text += page.extract_text() # extrai o texto de forma crua convertendo tudo em uma string 

    return text

def create_text_chunks(text):
    text_splitter = CharacterTextSplitter(
        separator='\n', # separador será o enter
        chunk_size=1500, # quantidade de caracteres que o texto deverá ser dividido
        chunk_overlap=30, # condição para fazer o chunk, ou seja, quantidade de caracteres que o próximo chunk deverá pegar do anterior
        length_function=len
    )

    chunks = text_splitter.split_text(text) # o objeto que agora contém as propriedades da importação "CharacterTextSplitter", ou seja, o resultado de tudo que foi usado como parâmetro no objeto "text_splitter" vem parar aqui

    return chunks