'''import os
print(os.cpu_count()) #I have 8 cpus on my Thinkpad


import torch
print(torch.cuda.is_available())
'''

import os
print(os.path.join(os.path.dirname(__file__), "experiments_pickle_files", "Dalle_val.pickle"))