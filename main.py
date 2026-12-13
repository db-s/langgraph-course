from dotenv import load_dotenv

load_dotenv()

from graph.graph import app

if __name__ == "__main__":
    print("Hello Advanced RAG!")

    # app.get_graph().draw_mermaid_png(output_file_path="flow.png")
    # response = app.invoke(input={"question": "how to make a pizza?"})
    response = app.invoke(input={"question": "what is agent memory?"})
    print(response)
