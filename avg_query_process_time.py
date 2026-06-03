from time import time_ns
import re

def process_queries(query_df, index_ref, index_type):
    """
    This function processes the queries in the queries DataFrame following the
    PyTerrier Index configuration and retrieves each query term's postings in
    the index.
    Parameters:
    -----------
    query_df : pd.DataFrame
    The queries DataFrame. Assumes columns 'qid' and 'query'.
    index_ref : str
    The path to the PyTerrier IndexRef.
    Returns:
    --------
    average_query_processing_time : float
    Average time of processing a single query, in milliseconds.
    average_query_postings_time : float
    Average time of retrieving query postings, in milliseconds.
    """
    processing_time = 0
    postings_time = 0

    # Need to tokenize the query df before (Mostly removes punctuations)
    tok = pt.rewrite.tokenise()
    query_df = tok(query_df)

    index = pt.IndexFactory.of(index_ref)
    
    # Set the global term pipeline to match the index configuration, so that
    # ApplyTermPipeline processes query terms the same way they were processed
    # during indexing (stemming, stopword removal, both, or neither).
    if index_type == 'default':
        pt.terrier.J.ApplicationSetup.setProperty("termpipelines", "Stopwords,PorterStemmer")
    elif index_type == "stop":
        pt.terrier.J.ApplicationSetup.setProperty("termpipelines", "Stopwords")
    elif index_type == "stem":
        pt.terrier.J.ApplicationSetup.setProperty("termpipelines", "PorterStemmer")
    else:
        pt.terrier.J.ApplicationSetup.setProperty("termpipelines", "")

    lex = index.getLexicon()
    inv = index.getInvertedIndex()
    not_found = {}
    for row in pt.tqdm(query_df.itertuples(index=False), total=len(query_df)):
        start_time = time_ns()
        # We are working with Terrier-core
        rq = pt.terrier.J.Request()
        rq.setQueryID(row.qid)
        rq.setOriginalQuery(row.query)
        rq.setIndex(index)
        pt.terrier.J.TerrierQLParser().process(None, rq)
        pt.terrier.J.TerrierQLToMatchingQueryTerms().process(None, rq)
        pt.terrier.J.ApplyTermPipeline().process(None, rq)
        processing_time += time_ns() - start_time
        for term in rq.getMatchingQueryTerms():
            term_str = term.getKey().toString()
            le = lex.getLexiconEntry(term_str)
            if le is None:
                # To store and look at the terms in query which do not appear in lexicon, uncomment the following lines.
                # But this might add to the posting time if number of terms not found in lexicon differ too much by index_type. 
                # if term_str in not_found:
                #     not_found[term_str] += 1 
                # else:
                #     not_found[term_str] = 1 
                continue
            for posting in inv.getPostings(le):
                posting.getId()
        postings_time += time_ns() - start_time
    avg_processing_time = round(processing_time / 1_000_000 / len(query_df), 2)
    avg_postings_time = round(postings_time / 1_000_000 / len(query_df), 2)
    return avg_processing_time, avg_postings_time, not_found