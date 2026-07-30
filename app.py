from graph import graph

def main():
    initial_state = {"company_name": "apple"}

    print("=" * 60)
    print("Starting Dynamic Risk Assessment Workflow...")
    print("=" * 60)

    print("\nInitial State:")
    for key, value in initial_state.items():
        print(f"{key}: {value}")

    print("\nInvoking the workflow graph...\n")

    final_state = graph.invoke(initial_state)

    print("\nWorkflow completed successfully!\n")

    print("Final State:")
    for key, value in final_state.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()