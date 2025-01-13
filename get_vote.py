import string
import numpy as np

VERBOSE = (1 if __name__ == "__main__" else 0)

def get_vote_weight(letter1, letter2, multiplicative_noise_sd=0, additive_noise_sd=0):
    """
    Calculate vote weight based on alphabetical distance.
    Returns value between 0-100 where:
    - 0 means letter1 (left) wins completely
    - 100 means letter2 (right) wins completely
    
    The weight is scaled based on the full alphabet range (A-Z),
    only reaching 0 or 100 when comparing A with Z.
    """
    max_dist = ord('Z') - ord('A')  # Maximum possible distance (25)
    dist = ord(letter1) - ord(letter2)
    
    # Base weight starts at 50 (neutral)
    # Scale adjustment based on full alphabet range
    if multiplicative_noise_sd:
        scaler = np.random.normal(loc=1,scale=multiplicative_noise_sd)
        if VERBOSE >= 2: print("true distance: " + str(dist) + ", noise scaler: " + str(scaler))
        dist *= scaler
        if VERBOSE >= 2: print("noisy distance: " + str(dist))
    
    adjustment = np.clip((dist / max_dist), -1, 1) # abs(adjustment) == 1 iff abs(dist) >= max_dist (accounting for noise)
    
    if additive_noise_sd:
        nudge = np.random.normal(loc=0, scale=additive_noise_sd)
        if VERBOSE >= 2: print("pre-nudge adjustment: " + str(adjustment) + ", post-nudge: " + str(adjustment + nudge))
        adjustment += nudge
        
    if VERBOSE >= 1: print(dist, adjustment)

    base_weight = 50
    adjustment = np.floor(50 * adjustment)
    return base_weight + adjustment

if __name__ == "__main__":
    out = ''
    for l in range(0,26,4):
        for r in range(0,26,6):
            left = string.ascii_uppercase[l]
            right = string.ascii_uppercase[r]
            weight = get_vote_weight(left,right, multiplicative_noise_sd=0.1, additive_noise_sd=0.05)
            out += (left + ',' + right + ': ' + str(weight)+ " | ")
        out += ('\n')
    print(out)