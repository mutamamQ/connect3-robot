from Game import *
import random
import connect3_helper as helper    # connects to the Pi when imported
from connect3_helper import *

#Global variables:
STABLE_READS=10      # same new board this many times in a row = the human has played
MAX_READS=600        # give up and ask after this many pictures
READ_WAIT=0.2        # seconds between pictures
Q_FILE='../connect3_Q1_selfplay.json'   # Q table trained as player 1
bad_reads=0          # pictures that could not be a real board
bad_moves=0          # pictures that were a real board but not one legal human move

def ask_lane(moves):
    lane = input(f'Your lane {moves}, or c to recalibrate: ')
    while not lane.isdigit() or int(lane) not in moves:
        if lane=='c':
            recalibrate()
        lane = input(f'Pick one of {moves}, or c to recalibrate: ')
    return int(lane)-1

def wait_for_human(state):
    # reads the board until the same legal human move shows STABLE_READS times in a row
    global bad_reads, bad_moves
    before=state_to_board(state)
    last=None
    count=0
    for i in range(MAX_READS):
        board=read_board()
        if not legal_board(board):
            bad_reads+=1
            count=0
            note='bad read'
        elif board==before:
            count=0
            note='no change'
        else:
            lane=human_lane(before,board)
            if lane is None:
                bad_moves+=1
                count=0
                note='bad move'
            elif lane==last:
                count+=1
                note=f'lane {lane+1} seen {count}'
            else:
                last=lane
                count=1
                note=f'lane {lane+1} seen 1'
            if count>=STABLE_READS:
                return lane
        #log (remove when development is over)
        print(f'picture {helper.log_count:04d}: {note}  {board}')
        Wait(READ_WAIT)
    print('could not read your move, bad reads',bad_reads,'bad moves',bad_moves)
    return None

def check_board(state):
    # after the robot's move the camera should agree with the game
    board=read_board()
    if board!=state_to_board(state):
        print('camera does not match the game')
        print('game  ',state_to_board(state))
        print('camera',board)
        if input('c to recalibrate, enter to go on: ')=='c':
            recalibrate()
    return

def player_move(state,player):
    check_board(state)
    print('your turn')
    lane=wait_for_human(state)
    if lane is None or lane not in valid_moves(state,player):
        lane=ask_lane([m+1 for m in valid_moves(state,player)])
    print('you played lane',lane+1)
    return lane

def robot_move(state,player,info):
    Q = info.Q
    actions = valid_moves(state,player)
    if state in Q:
        move = top_choice(actions,[Q[state][action] for action in actions])
    else:
        print('state not in Q table, random move')
        move = random.choice(actions)
    while input(f'Robot plays lane {move+1}, put a coin in the basket and press enter (c to recalibrate): ')=='c':
        recalibrate()
    play_move(move+1)    # goes back to the touch sensor after the drop
    return move

def main():
    start_calibration()
    setup()
    agent = Agent(robot_move)
    agent.Q = LoadTable(Q_FILE)
    g = Game()
    g.parent_dict = globals()
    g.run(agent, Agent(player_move))
    print('bad reads',bad_reads,'bad moves',bad_moves)


if __name__ == '__main__':
    try:
        main()
    finally:
        Shutdown()
