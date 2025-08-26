import mining.database as db
import os
from dotenv import load_dotenv

load_dotenv()

client = db.connect_elasticsearch()
resp = client.search(index=os.getenv("ES_INDEX", ""), query={"match_all": {}})
print("Got %d Hits:" % resp["hits"]["total"]["value"])
for hit in resp["hits"]["hits"]:
    print(hit)
