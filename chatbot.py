from gc import callbacks

from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.prompts import PromptTemplate
from langchain_community.llms import CTransformers
import chainlit as cl
from sympy.physics.units import temperature
from transformers.models.auto.image_processing_auto import model_type
from transformers.models.cvt.convert_cvt_original_pytorch_checkpoint_to_pytorch import embeddings

db_faiss_path='vectorstore/db_faiss'
custom_prompt="""Answer question only if you answer otherwise say that you dont know the answer
                Context:{context}
                Question:{question}"""
def set_custom_prompt():
    prompt=PromptTemplate(template=custom_prompt,input_variables=['context','question'])
    return prompt
def retrie_qa_chain(llm,prompt,db):
    qa_chain=RetrievalQA.from_chain_type(llm=llm,chain_type='stuff',
                                         retriever=db.as_retriever(search_kwargs={'k':2}),
                                         return_source_documents=True,
                                         chain_type_kwargs={'prompt':prompt})
    return qa_chain
def load_llm():
    llm=CTransformers(
       model= '' ,model_type='llama',max_new_tokens=1000,temperature=0.9 #  modelni o`rnatish kerak
    )
    return llm
def qa_bot():
    embeddings=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',model_kwargs={'device':'cpu'})
    db=FAISS.load_local(db_faiss_path,embeddings,allow_dangerous_deserialization=True)
    llm=load_llm()
    qa_prompt=set_custom_prompt()
    qa=retrie_qa_chain(llm,qa_prompt,db)
    return qa
def result(query):
    qa_result=qa_bot()
    response=qa_result({'query':query})
    return response
@cl.on_chat_start
async def start():
    chain=qa_bot()
    msg=cl.Message(content='The bot is running...')
    await msg.send()
    msg.content='Hello! How can I help you?'
    await msg.update()
    cl.user_session.set('Chain',chain)
@cl.on_message
async def main(message:cl.Message):
    chain=cl.user_session.get("chain")
    cb=cl.AsyncLangchainCallbackHandler(stream_final_answer=True,answer_prefix_tokens=['FINAL','ANSWER'])
    cb.answer_reached=True
    res=await chain.ainvoke(message.content,callbacks=[cb])

    answer=res['result']
    sources=res['source_documents']
    if sources is not None:
        answer+=f"Sources:{str(sources)}"
    else:
        answer+='No source'
    await cl.Message(content=answer).send()