import itertools   

ellipses = [1, 2, 3, 4, 5]

print(len(ellipses))
combinations = itertools.combinations(ellipses, 3)
n = 1
for combo in combinations:
    n += 1
    print(combo)

print(n)