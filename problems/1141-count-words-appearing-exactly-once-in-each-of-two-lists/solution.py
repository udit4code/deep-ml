def count_common_unique(list1, list2):
    # list1: list of strings
    # list2: list of strings
    # return an integer
    def get_frequency(array):
        frequency_map = {}
        for item in array:
            if item not in frequency_map:
                frequency_map[item] = 1
            else:
                frequency_map[item] += 1
        return frequency_map
    counts1 = get_frequency(list1) 
    counts2 = get_frequency(list2)

    return sum(1 for word, count in counts1.items() if count == 1 and counts2.get(word, 0) == 1)