import gc
import os
import shutil

gc.collect()
def Database_drop_function():
# Now delete ChromaDB
    try:
        if os.path.exists("chroma_DB"):

            shutil.rmtree(
                "chroma_DB",
                ignore_errors=False)
            shutil.rmtree(
                        "pdf_files",
                        ignore_errors=False)
            print("✅ Complete ChromaDB deleted")
    except Exception as e:
        print("✅ Complete ChromaDB NOT deleted")       

if __name__ == "__main__":    
   Database_drop_function() 