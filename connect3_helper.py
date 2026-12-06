from Robot373.zmq import *
from Game import Board
import math
import os
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from PIL import Image
client=setup_client(server_address="100.70.153.8:5555")   # Tailscale address of the Pi, works from any network

#Global variables:
BASKET_SIGN=-1       # positive power moves the basket toward home, so flip it
FLAP_SIGN=1          # positive power closes the flap
MOVE_SPEED=300       # motor degrees per second
FLAP_SPEED=90        # about 1 second for the swing (tune this)
SLOW_SPEED=60        # near the target
SLOW_ZONE=60         # motor degrees
TOLERANCE=5          # motor degrees (about 1 mm of basket travel)
DEG_PER_MM=360/(math.pi*24)   # pinion is 24 mm across
HOME_TO_FIRST=54     # mm, home to the nearest column (basket flush with the rail end)
COL_PITCH=44         # mm
ROWS=4
COLS=5
HOME_NEAR=60         # motor degrees, the fast return stops here and home() does the rest
FLAP_TIMEOUT=3       # seconds
FLAP_MISS=15         # degrees, more than this off and the move stops
FLAP_CLOSED=0        # degrees, 0 is the flap resting on its closed stop
FLAP_OPEN=-90        # flap hanging down
DROP_WAIT=1          # seconds
CAMERA='/dev/video4'
PHOTO='board.jpg'
BRIGHTNESS=128       # camera default (255 washes the colours out)
SETTLE_FRAMES=5      # frames thrown away so the exposure settles
LOG_DIR='log'        # every picture is also saved here (remove when development is over)
log_count=0
CALIBRATION='vision_dev/click/calibration.json'
FLAT_W=1392          # px, size of the flattened picture
FLAT_H=784
CROP_HALF=56         # px, 0.8 of the 70 px hole radius in the flat picture
CROP_SIZE=16         # px, each hole is shrunk to 16x16
EDGE=4               # px trimmed off each side of the crop before the colour test
SAT_MIN=140          # below this saturation (0-255) the hole is empty
VAL_MIN=50           # below this brightness (0-255) the hole is empty
HUE_SPLIT=12         # OpenCV hue 0-180: red is below HUE_SPLIT or above HUE_RED_HIGH
HUE_RED_HIGH=160
HUE_YELLOW_HIGH=50   # yellow is between HUE_SPLIT and this, the rest (blue board) is empty
ROBOT_PIECE=1        # how the camera sees the robot's pieces (1 red, 2 yellow)
HUMAN_PIECE=2

#Robot motion
def setup():
    # start with the basket near home, the flap can be anywhere
    global basket, flap, touch
    basket,flap=Motors('AD')
    touch=Sensors('touch')   # S1 touch
    home()
    home_flap()
    return

def stop(motor, settle=0.3):
    motor.power=0
    Wait(settle)
    return

def move_to(motor, sign, target, speed, timeout=10):
    # the brick holds the speed itself, so it starts gently and still pushes through friction
    timer=Timer()
    for attempt in range(3):
        while timer.value<timeout:
            error=target-motor.position*sign
            if abs(error)<=TOLERANCE:
                break
            s=speed if abs(error)>SLOW_ZONE else SLOW_SPEED
            motor.degrees_per_second=(s if error>0 else -s)*sign
            Wait(0.005)
        stop(motor)
        if abs(target-motor.position*sign)<=TOLERANCE:
            break
    return target-motor.position*sign

def move_flap(target, what):
    if abs(move_to(flap,FLAP_SIGN,target,FLAP_SPEED,FLAP_TIMEOUT))>FLAP_MISS:
        raise RuntimeError('flap did not '+what)
    return

def home(timeout=10):
    # creeps toward home until the touch sensor is pressed, then zeros the encoder
    timer=Timer()
    basket.degrees_per_second=-SLOW_SPEED*BASKET_SIGN
    while not touch.value and timer.value<timeout:
        Wait(0.01)
    stop(basket)
    if not touch.value:
        raise RuntimeError('home not found')
    basket.reset_position()
    return

def home_flap(timeout=4):
    # closes the flap until it rests on its stop, zeros the encoder there, then opens it
    flap.degrees_per_second=SLOW_SPEED*FLAP_SIGN
    timer=Timer()
    still=Timer()
    last=flap.position
    while timer.value<timeout and still.value<0.4:
        Wait(0.05)
        if abs(flap.position-last)>2:
            last=flap.position
            still=Timer()
    stop(flap)
    flap.reset_position()
    move_flap(FLAP_OPEN,'open')
    return

def lane_degrees(lane):
    # lanes 1-5 left to right from the front, home is on the right
    return (HOME_TO_FIRST+(COLS-lane)*COL_PITCH)*DEG_PER_MM

def play_move(lane):
    move_flap(FLAP_CLOSED,'close')
    print('lane',lane,'err',move_to(basket,BASKET_SIGN,lane_degrees(lane),MOVE_SPEED))
    move_flap(FLAP_OPEN,'open')
    Wait(DROP_WAIT)
    move_to(basket,BASKET_SIGN,HOME_NEAR,MOVE_SPEED)
    home()
    return

#Camera
def take_photo():
    # one picture from the laptop camera, saved as PHOTO
    global log_count
    cam=cv2.VideoCapture(CAMERA,cv2.CAP_V4L2)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH,1600)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT,896)
    cam.set(cv2.CAP_PROP_BRIGHTNESS,BRIGHTNESS)
    for i in range(SETTLE_FRAMES):
        cam.read()
    ok,frame=cam.read()
    cam.release()
    if not ok:
        raise RuntimeError('camera did not give a picture')
    cv2.imwrite(PHOTO,frame)
    #log (remove when development is over)
    os.makedirs(LOG_DIR,exist_ok=True)
    log_count+=1
    cv2.imwrite(f'{LOG_DIR}/{log_count:04d}.jpg',frame)
    return

#Read state
def hole_centre(row, col):
    # where the hole sits in the flat picture
    return (86+44*col)*4,(38+40*row)*4

def flatten(image, cal):
    # moves the 20 clicked holes onto a straight grid
    h,w=image.shape[:2]
    sx=w/cal['width']
    sy=h/cal['height']
    clicked=[]
    flat=[]
    for k in range(ROWS*COLS):
        x,y=cal['points'][k]
        clicked.append([x*sx,y*sy])
        flat.append(hole_centre(k//COLS,k%COLS))
    H,mask=cv2.findHomography(np.array(clicked,dtype=np.float64),np.array(flat,dtype=np.float64),0)
    return cv2.warpPerspective(image,H,(FLAT_W,FLAT_H))

def crop_hole(flat, row, col):
    x,y=hole_centre(row,col)
    crop=flat[y-CROP_HALF:y+CROP_HALF,x-CROP_HALF:x+CROP_HALF]
    return cv2.resize(crop,(CROP_SIZE,CROP_SIZE),interpolation=cv2.INTER_AREA)

def classify(crop):
    # 0 empty, 1 red, 2 yellow
    centre=crop[EDGE:-EDGE,EDGE:-EDGE]
    hsv=cv2.cvtColor(centre,cv2.COLOR_BGR2HSV).reshape(-1,3).astype(float)
    if hsv[:,1].mean()<SAT_MIN or hsv[:,2].mean()<VAL_MIN:
        return 0
    # average the hue around a circle so red near 0 and near 180 stays red
    a=hsv[:,0]*np.pi/90
    hue=(np.arctan2(np.sin(a).mean(),np.cos(a).mean())*90/np.pi)%180
    if hue<HUE_SPLIT or hue>HUE_RED_HIGH:
        return 1
    if hue<HUE_YELLOW_HIGH:
        return 2
    return 0

def read_state(filename, cal=None):
    # picture -> 4 rows of 5 as the camera sees them: 0 empty, 1 red, 2 yellow
    if cal is None:
        cal=json.load(open(CALIBRATION))
    flat=flatten(cv2.imread(filename),cal)
    board=[]
    for r in range(ROWS):
        row=[]
        for c in range(COLS):
            row.append(classify(crop_hole(flat,r,c)))
        board.append(row)
    return board

def read_board():
    take_photo()
    return read_state(PHOTO)

def find_move(before, after):
    # lane (0-4) that got a new piece, None if it is not exactly one new piece
    new=[]
    for r in range(ROWS):
        for c in range(COLS):
            if before[r][c]==0 and after[r][c]!=0:
                new.append(c)
            elif before[r][c]!=after[r][c]:
                return None
    if len(new)!=1:
        return None
    return new[0]

#Calibration
def spacing(points):
    # average distance between neighbours in a row
    total=0
    for r in range(ROWS):
        for c in range(COLS-1):
            a=points[r*COLS+c]
            b=points[r*COLS+c+1]
            total+=((a[0]-b[0])**2+(a[1]-b[1])**2)**0.5
    return total/(ROWS*(COLS-1))

def check_points(points):
    for r in range(ROWS):
        row=points[r*COLS:(r+1)*COLS]
        for c in range(COLS-1):
            if row[c+1][0]<=row[c][0]:
                print('row',r+1,'does not go left to right')
        if r>0 and row[0][1]<=points[(r-1)*COLS][1]:
            print('row',r+1,'is not below row',r)
    return

def calibrate(photo, out):
    # click the 20 holes: top left first, left to right, row by row
    # right click (or backspace) undoes the last click
    im=Image.open(photo)
    plt.figure(figsize=(12,7))
    plt.imshow(im)
    plt.title('click the 20 holes: top left first, left to right, row by row')
    points=plt.ginput(ROWS*COLS,timeout=0)
    if len(points)<ROWS*COLS:
        print('only',len(points),'clicks, nothing saved')
        return False
    check_points(points)
    radius=0.4*spacing(points)
    for x,y in points:
        plt.gca().add_patch(plt.Circle((x,y),radius,fill=False,color='lime'))
    plt.title('close the window to save')
    plt.show()
    cal={'width':im.size[0],'height':im.size[1],'points':[[round(x,1),round(y,1)] for x,y in points],'radius':round(radius,1)}
    json.dump(cal,open(out,'w'))
    print('saved',out,'radius',cal['radius'])
    return True

def recalibrate():
    # takes a picture and opens the click window: click the 20 holes, then close the window
    take_photo()
    calibrate(PHOTO,CALIBRATION)
    return

def start_calibration():
    # at launch: keep the saved clicks or click again
    if os.path.exists(CALIBRATION):
        if input('enter to use the saved camera calibration, c to redo it: ')!='c':
            return
    recalibrate()
    return

#Connect 3 (from Connect-3.ipynb)
def initial_state():
    b = Board(4,5)
    b.pieces = ['.','x','O']
    return b

def show_state(state,player):
    print(state)
    return

def valid_moves(state,player):
    nrows,ncols=state.shape
    moves = []
    for i in range(ncols):
        if state[0,i]==0:
            moves.append(i)
    return moves

def update_state(state,player,move):
    nrows,ncols=state.shape
    for i in range(nrows-1,-1,-1):
        if state[i,move]==0:
            state[i,move]=player
            break
    return state

def win_status(state,player):
    opponent = 3-player
    for line in list(state.rows(3)) + list(state.cols(3)) + list(state.diags(3)):
        if line == [player,player,player]:
            return 'win'
        elif line == [opponent,opponent,opponent]:
            return 'lose'
    if valid_moves(state,player) == []:
        return 'stalemate'
    return None

#Board checks
def state_to_board(state):
    # game state -> 4 rows of 5 in camera numbers
    board=[]
    for r in range(ROWS):
        row=[]
        for c in range(COLS):
            if state[r,c]==1:
                row.append(ROBOT_PIECE)
            elif state[r,c]==2:
                row.append(HUMAN_PIECE)
            else:
                row.append(0)
        board.append(row)
    return board

def legal_board(board):
    # no floating pieces, and the counts fit taking turns with the robot first
    for c in range(COLS):
        seen=False
        for r in range(ROWS):
            if board[r][c]!=0:
                seen=True
            elif seen:
                return False
    robot_count=sum(row.count(ROBOT_PIECE) for row in board)
    human_count=sum(row.count(HUMAN_PIECE) for row in board)
    return robot_count-human_count in (0,1)

def human_lane(before, after):
    # the lane where exactly one human piece was added, None otherwise
    lane=find_move(before,after)
    if lane is None:
        return None
    for r in range(ROWS):
        if before[r][lane]==0 and after[r][lane]!=0:
            if after[r][lane]!=HUMAN_PIECE:
                return None
            if r<ROWS-1 and before[r+1][lane]==0:
                return None    # not the lowest free row
    return lane
