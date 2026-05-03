ALGORITHMS = {
    "Existing": "Existing LSTM	",
    "Proposed": "Proposed CQKSAN	",
    "Extension": "Extension CQKSAN + BIGRU	",
    
}
def get_algo(name):
    return ALGORITHMS.get(name)
