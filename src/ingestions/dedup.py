

# Deduplication Flag Score:
# 1. File has similar content from the ingested document - 100%
# 2. File has nearly similar content from the ingested document - 80%
# 3. File has similar file name from the ingested document - 15%
# 4. File has similar uploader from the ingested document - 5%

# Flow:
# 1. Hash the file content 
# 2. Run the comparison of the incoming hashed file content against to the stored hash content
# 3. If deduplication score is >= 80%: 
#       Proceed in chunking and embedding pipeline the incoming file then drop the embeddings of the identical document by id 

from pathlib import Path



class Deduplication:
    def __init__(self, path: Path | str):
        self.path = Path(path)


    def 