from langgraph.graph import StateGraph

from graph import Graph

def main():
    graph = Graph()
    initial_state = {
        'top_k': 3,
        'messages': [],
        'user_question': 'What are the requirements for ensuring consumer protection when using artificial intelligence systems in the current state?',
        'documents_fetched': [],
        'further_questions': '',
        'final_documents_fetched': [],
        'tools_called': [],
        'user_question_entities': [],
        'document_entities': [],
        'relationships': {},
        'retry_count': 0,
        'max_retries': 3,
        'interactive': False,
    }

    app = Graph().compile()

    final_state = app.invoke(initial_state, config={"configurable": {"thread_id": "cli"}})

    print("Final set of document", final_state.get('final_documents_fetched'))

if __name__ == '__main__':
    main()