# -*- coding: utf-8 -*-
"""
Created on Thu May 16 16:28:18 2024

@author: NJ141ZZ
"""

import os
import streamlit as st
from langchain.chains import GraphCypherQAChain
from langchain.graphs import Neo4jGraph
#from langchain_openai import ChatOpenAI
from langchain_openai import AzureChatOpenAI
from langchain_community.callbacks.streamlit import (
    StreamlitCallbackHandler,
) 
st_callback = StreamlitCallbackHandler(st.container())



st.markdown("<h1 style='text-align: center;'>Hello Everyone</h1>", unsafe_allow_html=True)
st.markdown("Welcome to app.")


class CypherAssistantApp:
    def __init__(self):
        # Set environment variables
        self.setup_environment()

        # Initialize AzureChatOpenAI
        self.client = AzureChatOpenAI(
            temperature=0,
            openai_api_key="",
            api_version="2023-05-15",
            azure_endpoint='https://capstoneproject.openai.azure.com/',
            azure_deployment= 'genai'
        )

        # Initialize Neo4jGraph
        self.graph = Neo4jGraph()
        self.graph.refresh_schema()

        # Initialize GraphCypherQAChain with AzureChatOpenAI
        self.chain = GraphCypherQAChain.from_llm(self.client, graph=self.graph, verbose=True, return_intermediate_steps=True)

        # Initialize Streamlit callback handler
        self.st_callback = StreamlitCallbackHandler(st.container())

        # Initialize session state for messages if not already present
        if "messages" not in st.session_state or st.sidebar.button("Clear conversation history"):
            st.session_state["messages"] = [{"role": "assistant", "content": "How can I help you?"}]

    def setup_environment(self):
        os.environ['NEO4J_URI'] = "bolt://44.201.188.98:7687"
        os.environ['NEO4J_USERNAME'] = "neo4j"
        os.environ['NEO4J_PASSWORD'] = "valley-fountains-rocket"
        os.environ['AZURE_OPENAI_API_KEY'] = ""
        os.environ['AZURE_ENDPOINT'] = "https://genaiprj.openai.azure.com/"
        os.environ['AZURE_DEPLOYMENT'] = "genai"

    def display_messages(self):
        for msg in st.session_state["messages"]:
            st.chat_message(msg["role"]).write(msg["content"])

    def handle_user_input(self):
        prompt = st.chat_input()
        if prompt:
            st.session_state["messages"].append({"role": "user", "content": prompt})
            st.chat_message("user").write(prompt)
            with st.chat_message("assistant"):
                response = self.chain.invoke({"query": prompt})
                st.write(response['result'])

    def run(self):
        self.display_messages()
        self.handle_user_input()

if __name__ == "__main__":
    app = CypherAssistantApp()
    app.run()
