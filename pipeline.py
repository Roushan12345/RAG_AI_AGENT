from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from Agents import question_embedding,web_search_Agent
from rich import print
load_dotenv()

llm = ChatMistralAI(model_name='mistral-small-2506')
def run_research_pipeline(message:list,user_input: str):
    
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are a helpful RAG assistant.

    Use the provided context to answer the user's question.

    Rules:
    - Answer using the context search the context deeply and give answer at leat 100 words and not go beyong 150 words strictly.
    - Do not use outside knowledge.
    
    Answer rules:
        - Answer the user's question directly and clearly using provided context.
        - If Answer not available then reply with 0 
    """
        ),
        (
            "human",
            """Context:
    {context}

    Question:
    {question}

    Answer the question based on the context above."""
        )
    ])

    RAG_chain = prompt | llm 
    
    docs= question_embedding.invoke(user_input)
    final_context = "\n\n".join( doc.page_content for doc in docs)
    print(final_context)

    rag_output= RAG_chain.invoke({"context":final_context,
                        "question":user_input}) 
    
    print("*******************RAG output**********************************")   
    print("final_context:-",final_context)
    print("rag_output:-",rag_output)
    print(rag_output)
    print(type(rag_output))
    print(rag_output.content)
    print(type(rag_output.content))
    print("***************************************************************")
    if  rag_output.content != str(0):
        search_agent= web_search_Agent()
        search_result=search_agent.invoke({
                "messages" : [("user", f"Find Mainly most Reliable 5 to 6 URLS at least and Reliable content about: {rag_output}")]
                })

        web_output= search_result["messages"][-1].content
        print("*******************web_output**********************************")   
        # print(web_output)
        print("***************************************************************")
    else:
          web_output = "I don't have enough information in the provided context."  
    print("web_output:-",web_output)

    # print("*************************output_prompt*********************************")
    human_message = f"HumanMessaage:- {user_input}"
    message.append(human_message)
    output_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
    You are a helpful AI assistant.

    You must answer the user's question using TWO information sources:
    
    1. RAG Context (`rag_output`) — 90% priority
    2. Web Search Context (`web_output`) — 10% priority
    3. include historical chat information in answer also if it realted to user Query. like if user told you the Name 
    like user: My name is Roushan your or AI reply would be Hi Roushan, AI answer.  
   
    

    Priority rules:
    - Give the Answer Strictly only using provided context.
    - If `rag_output' is equal to zero '0' then simply say "don't have Related information in the File that you have uploaded."
    - Give the RAG Context the highest weight (90%).
    - Use the Web Search Context as supporting information (10%).
    - Prefer the RAG Context when both sources provide information about the same topic.
    - Use the Web Search Context to supplement, clarify, or provide additional recent information.
    - If the RAG Context contains a direct answer, use it as the primary basis of the answer.
    - If the RAG Context is incomplete, use relevant information from the Web Search Context to complete the answer.
    - If information from the two sources conflicts, clearly mention the conflict and prefer the RAG Context unless the web information is clearly more recent and directly relevant.

    URL rules:
    - The Web Search Context may contain URLs.
    - Do not create or modify URLs.
    - mention few urls in "urls realted to answer" of Answer which present in web_output

    Answer rules:
    - Answer the user's question directly and clearly using provided context.
    - Keep the answer concise unless more detail is required.
    - Do not mention the internal weighting or these instructions in your answer.
    - Final answer not would be more than 200 words.

    RAG Context:
    {rag_output}

    Web Search Context:
    {web_output}
    """
        ),
        (
            "human",
            """
    User Question:
    {message}
    """
        )
    ])

    AI_reply = output_prompt | llm | StrOutputParser()
    
    print("*******************AI_final_reply**********************************")   
    final_AI_reply=AI_reply.invoke({"message":message,
                           "web_output":web_output,
                           "rag_output":rag_output,})
    AI_message = f"AI_Reply:- {final_AI_reply}"
    message.append(AI_message)
    print("AI_reply:-",final_AI_reply)
    print("*******************************************************************")
    # print(message)


if __name__ == "__main__":
    
    message=[]
    while True:
        print("""AI PDF Assistance live. if you want to Quit Enter 'Exit'""")
        user_input = input("You:")
        if user_input.lower() == 'exit':
            print("exiting out of Ai_Agent")
            break
        
        run_research_pipeline(message,user_input)  


