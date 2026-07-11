from utils.pdf_loader import load_pdf
from utils.splitter import split_documents

docs = load_pdf("data/paper.pdf")

chunks = split_documents(docs)

for i, chunk in enumerate(chunks):

    if chunk.metadata["page"] == 0:

        print("="*80)
        print(i)
        print(chunk.page_content)