import time, glob, os
import cv2, numpy as np, onnxruntime as ort


# load the YUNET model
det = cv2.FaceDetectorYN.create('models/face_detection_yunet_2023mar.onnx', '', (320, 320), 0.7)

#load the recognition model
net = ort.InferenceSession('models/w600k_mbf.onnx', providers=['CPUExecutionProvider'])
INPUT = net.get_inputs()[0].name

#target position of a face, 112x112 face crop based on 5 landmarks : 2 eyes, 1 nose tip and 2 mouth corners
TEMPLATE = np.float32([[38.29, 51.70], [73.53, 51.50], [56.03, 71.74],
                       [41.55, 92.37], [70.73, 92.20]])

#function used to embed from a photo to an embedding
def embed(path):
    #read the file
    img = cv2.imread(path)
    if img is None:
        raise SystemExit('Cannot read ' + path)

    #shrinks the images to 640 pixels longest edge    
    s = min(1.0, 640 / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=s, fy=s)

    #detects the faces 
    det.setInputSize((img.shape[1], img.shape[0]))
    faces = det.detect(img)[1]
    if faces is None:
        raise SystemExit('No face found in ' + path)

    # pick the largest face
    f = max(faces, key=lambda r: r[2] * r[3])
    #select the landmarks
    pts = f[4:14].reshape(5, 2).astype(np.float32)

    #apply rotation, uniform scale and shift as to better match the template
    M = cv2.estimateAffinePartial2D(pts, TEMPLATE, method=cv2.LMEDS)[0]
    face = cv2.warpAffine(img, M, (112, 112))

    #prepares the network input
    blob = cv2.dnn.blobFromImage(face, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)

    #run the model
    e = net.run(None, {INPUT: blob})[0][0]
    return e / np.linalg.norm(e), face

# returns the name from the folder
def person(p):
    return os.path.basename(os.path.dirname(p))

# fomats the output file using the names
def tile(face, text):
    t = cv2.copyMakeBorder(cv2.resize(face, (224, 224)), 0, 30, 0, 0,
                           cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, text, (4, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return t


#verify the input files 
refs = sorted(glob.glob('data/ref/*/*'))
tests = sorted(glob.glob('data/test/*/*'))
assert len(refs) == 35 and len(tests) == 10, (len(refs), len(tests))

#embed the images
gallery = [embed(p) for p in refs]
#process the images
E = np.stack([g[0] for g in gallery])

#save the result
os.makedirs('results', exist_ok=True)
rows, top1, hits, times = [], 0, 0, []
for q in tests:
    start = time.time()
    e, face = embed(q)
    d = 1 - E @ e
    best = np.argsort(d)[:3]
    times.append(time.time() - start)
    top1 += person(refs[best[0]]) == person(q)
    hits += sum(person(refs[i]) == person(q) for i in best)
    print(q, ' | '.join(f'{refs[i]} {d[i]:.3f}' for i in best))
    rows.append(np.hstack([tile(face, 'TEST ' + person(q))] +
                [tile(gallery[i][1], f'{person(refs[i])} {d[i]:.2f}') for i in best]))
cv2.imwrite('results/results.png', np.vstack(rows))
print(f'Rank-1: {top1}/10  Correct in top-3: {hits}/30  Mean time: {np.mean(times):.2f} s')
