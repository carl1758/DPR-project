from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculateStandardRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / query.getNumberOfRelevantDocuments() #for when len(relevancies) < # of relevant documents

def calculatePrecision(relevancies: list[bool]):
    return sum(relevancies) / len(relevancies)

def calculateReciprocalRank(relevancies: list[bool]):
    if True in relevancies: 
        return 1 / (relevancies.index(True) + 1)
    return 0

def perQueryScores(relevancies, queries):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'

    scores = {
        'recall': [],
        'std_recall': [],
        'reciprocal_rank': [],
        'precision': [],
    }

    for i in range(len(queries)):
        scores['recall'].append(calculateRecall(relevancies[i], queries[i]))
        scores['std_recall'].append(calculateStandardRecall(relevancies[i], queries[i]))
        scores['reciprocal_rank'].append(calculateReciprocalRank(relevancies[i]))
        scores['precision'].append(calculatePrecision(relevancies[i]))

    return scores

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    scores = perQueryScores(relevancies, queries)
    scores_avg = {}
    n_queries = len(queries)

        
    
    scores_avg['recall'] = sum(scores['recall']) / n_queries
    scores_avg['std_recall'] = sum(scores['std_recall']) / n_queries
    scores_avg['precision'] = sum(scores['precision']) / n_queries
    scores_avg['MRR'] = sum(scores['reciprocal_rank']) / n_queries
    return scores_avg, scores






