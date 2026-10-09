import json
import sys


def check_notebook_outputs(notebook_file):
    try:
        with open(notebook_file, "r", encoding="utf-8") as f:
            notebook = json.load(f)
    except Exception as e:
        print(f"Error opening or parsing {notebook_file}: {e}")
        return True  # Assume outputs are present to err on the side of caution

    has_outputs = any(
        cell.get("outputs")
        for cell in notebook.get("cells", [])
        if cell["cell_type"] == "code"
    )
    return has_outputs


if __name__ == "__main__":
    notebooks_with_outputs = []
    for notebook_file in sys.argv[1:]:
        if check_notebook_outputs(notebook_file):
            notebooks_with_outputs.append(notebook_file)

    if notebooks_with_outputs:
        print("Notebooks with outputs detected:")
        for notebook in notebooks_with_outputs:
            print(notebook)
        print("")
        print(
            "Consider clearing the outputs of these notebooks before commiting to prevent commiting sensitive data"
        )
        print(
            "If you would like to commit with outputs use `cz commit -- --no-verify or `git commit --no-verify`"
        )
        sys.exit(1)
    else:
        sys.exit(0)
