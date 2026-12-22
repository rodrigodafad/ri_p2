# State of the match, published by the referee in /game/state
uint8 PHASE_WAITING = 0
uint8 PHASE_HIDING = 1
uint8 PHASE_SEARCHING = 2
uint8 PHASE_SEEKERS_WIN = 3
uint8 PHASE_HIDERS_WIN = 4

uint8 phase
float32 phase_time_left
float32 total_time
float32 min_distance
uint8 n_seekers
uint8 n_free_hiders
string[] captured
