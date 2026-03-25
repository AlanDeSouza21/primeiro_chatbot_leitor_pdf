import streamlit as st
from utils import text
from utils import process_embeddings
from streamlit_chat import message

def main():
    # INICIO INTERFACE
    st.set_page_config(page_title='converse com seu arquivo', page_icon=':books:')

    st.header('Converse com seus arquivos')
    user_question = st.text_input("Faça uma pergunta para mim!")

    if('conversation' not in st.session_state): # serve para inicializar e garantir que a variável conversation exista dentro do estado da sessão do Streamlit.
        st.session_state.conversation = None


    if (user_question): # if só mostra o que é verdadeiro ou falso, nesse caso está informando que quando o campo de texto para pergunta do usuario estiver preenchido os comandos abaixo serão executados 
        result = st.session_state.conversation(user_question) # armazena a resposta do chatbot

        # LOOP RESPONSÁVEL POR CRIAR A SEQUENCIA DE PERGUNTAS E RESPOSTA CRIANDO ASSIM UM HISTÓRICO MOMENTANEO NA INTERFACE DO USUARIO
        for i, msg in enumerate(result['chat_history']): # "result" nesse caso armazena todas as resposta desse modelo que por ser um modelo mais simples não consegue dar apenas uma resposta; por consequencia essa linha se faz necessário para enumerar as respostas dadas pelo chatbot
            if i % 2 == 0: # pelo padrão do chatbot toda vez que o indice da conversa for par é porque a mensagem é do usuario
                message(msg.content, is_user=True, key=str(i)) # mensagem do usuário
            else:
                resposta = msg.content.strip().split("\n")[0] # "resposta" recebe o texto bruto da resposta da IA; ".strip()" remove espaços extras no começo e no fim; ".split("\n")" divide o texto em linhas (quebra pelo ENTER); [0] pega somente a primeira linha

                resposta = resposta.replace("Resposta", "").strip() # remove a palavra "Resposta" do texto
    
                message(resposta, is_user=False, key=str(i)) # mensagem do chatbot

    with st.sidebar:
        
        st.subheader('Seus Arquivos') # sub header
        pdf_docs = st.file_uploader("Carregue seu arquivos em formato PDF", accept_multiple_files=True) # 1º - sidbar para carregar os arquivos, a variavel "pdf_docs" armazena o arquivo; "accept_multiple_files=True" serve para carregar múltiplos arquivos 

        #print(pdf_docs)        
        if st.button('Processar'): # 2º - botão de processar 
            all_files_text = text.process_files(pdf_docs) # função que está localizada no arquivo "text.py" serve para pegar o conteúdo de texto do pdf e processa-lo

            #print(all_files_text) # mostra o resultado da função anterior
            chunks = text.create_text_chunks(all_files_text) # Pega o resultado da função anterior que está localizada no mesmo arquivo dessa e utiliza o processamento de dados que foi feito para criar os chunks, ou seja, faz a separação dos dados        

            vectorstore = process_embeddings.create_vectorstore(chunks) # função localizada no arquivo "process_embeddings" que utiliza o modelo "sentence-transformers/all-MiniLM-L6-v2" para transformar textos em vetores numéricos e armazená-los em um banco vetorial (FAISS)

            #print(vectorstore)
            st.session_state.conversation = process_embeddings.create_conversation_chain (vectorstore) # "st" representa a biblioteca do streamlit; ".session_state" serve para evitar que o carregamento da interface do streamlit ocasione o apagamento desnecessário do processamento do chatbot, em resumo essa parte do código serve para preservar a resposta do chatbot; "process_embeddings.create_conversation_chain (vectorstore)" utiliza o resultado da função anterior como parâmetro para criar a cadeia de conversação, a explicação está na função está onde ela foi declarada no arquivo "process_embeddings"
        # FIM INTERFACE

if __name__ == "__main__":
    main()