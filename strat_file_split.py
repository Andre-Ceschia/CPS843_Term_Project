import os
import random
import shutil

NORMAL_DATA = "./raw/normal"
MAL_DATA = "./raw/malignant"
BEN_DATA = "./raw/benign"

TEST_RATIO = 0.2

normal_files = os.listdir(NORMAL_DATA)
mal_files = os.listdir(MAL_DATA)
ben_files = os.listdir(BEN_DATA)

test_normal_files = random.sample(normal_files, k=int(TEST_RATIO * len(normal_files)))
test_mal_files = random.sample(mal_files, k=int(TEST_RATIO * len(mal_files)))
test_ben_files = random.sample(ben_files, k=int(TEST_RATIO * len(ben_files)))

train_normal_files = list(set(normal_files).difference(set(test_normal_files)))
train_mal_files = list(set(mal_files).difference(set(test_mal_files)))
train_ben_files = list(set(ben_files).difference(set(test_ben_files)))

split = {
    "normal": [train_normal_files, test_normal_files],
    "malignant": [train_mal_files, test_mal_files],
    "benign": [train_ben_files, test_ben_files] 
}

try:
    os.mkdir("./train")
except:
    pass
try:
    os.mkdir("./test")
except:
    pass


for file_type in split:
    try:
        os.mkdir(f"./train/{file_type}")
    except:
        pass

    try:
        os.mkdir(f"./test/{file_type}")
    except:
        pass

    for train_file in split[file_type][0]:
        shutil.copy2(f"./raw/{file_type}/{train_file}", f"./train/{file_type}/{train_file}")

    for test_file in split[file_type][1]:
        shutil.copy2(f"./raw/{file_type}/{test_file}", f"./test/{file_type}/{test_file}")






