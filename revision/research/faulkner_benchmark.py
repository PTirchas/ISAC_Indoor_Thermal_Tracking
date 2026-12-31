"""Reconstruct the Faulkner benchmark and test causal measured sensing references."""

import argparse
from pathlib import Path
import subprocess

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from torch import nn

from checks.io_utils import load_json
from jispin.io import ROOT, csv_file, json_file, new_stage, npz_file, sha256, tree_hash
from research.faulkner_data import (CausalPreprocess, SENSOR_XY, axis_zone, audit, blocked_split, local_coords,
                                    paper_preprocess, recordings, survey_to_world, temporal_indices)
from research.thermal_measured import calibrate_orientation, rig_axes
from research.thermal_measured_cnn import inputs as prior_inputs


REFERENCE = {"Weighted KNN": [[.094,.278,.219],[.257,1.273,.528],[.185,.474,.329]],
             "2D-CNN": [[.029,.068,.038],[.188,.833,.420],[.209,.825,.401]],
             "CNN-LSTM": [[.027,.068,.036],[.162,.758,.458],[.248,.846,.424]],
             "Ridge": [[.600,1.267,.732],[.652,1.533,.847],[.716,1.453,.850]]}
DAY2 = ("day2-S1","day2-S2","day2-S3","day2-S4")


def blocks(incoming, channels, kernel):
    body = []
    for _ in range(3):
        body.extend([nn.Conv2d(incoming,channels,kernel,padding="same"),nn.BatchNorm2d(channels),nn.ReLU()])
        incoming = channels
    return nn.Sequential(*body)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = blocks(1,16,7)
        self.readout = nn.Linear(16*64,2)

    def forward(self, image):
        return self.readout(self.body(image[:,None]).flatten(1))


class CausalCNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = blocks(1,8,2)
        self.first = nn.LSTM(8*64,64,batch_first=True)
        self.second = nn.LSTM(64,16,batch_first=True)
        self.readout = nn.Linear(16,2)

    def forward(self, image):
        batch, time, rows, columns = image.shape
        features = self.body(image.reshape(-1,1,rows,columns)).reshape(batch,time,-1)
        past, _ = self.first(features)
        latent, _ = self.second(past)
        return self.readout(latent[:,-1])


def classical(kind):
    if kind == "ridge":
        return Ridge(alpha=5.5)
    return KNeighborsRegressor(n_neighbors=22, weights="distance", metric="chebyshev", algorithm="brute", n_jobs=1)


def centers(hist, subset):
    """Keep histories in their true data partition without compressing FOV gaps."""
    return np.maximum(hist[subset], subset[0])


def train_network(network, x, target, split, histories, epochs, path):
    torch.manual_seed(42723)
    model = network()
    optimizer = torch.optim.Adam(model.parameters(),lr=.001)
    x = torch.from_numpy(x)
    y = torch.as_tensor(target,dtype=torch.float32)
    loss = nn.MSELoss()
    best = float("inf")
    history = []
    wait = 0
    train = split["train"]
    validation = split["validation"]
    if histories is not None:
        train_history = centers(histories,train)
        validate_history = centers(histories,validation)
    for epoch in range(epochs):
        model.train()
        for choose in torch.randperm(len(train)).split(128 if histories is None else 96):
            selected = train[choose.numpy()]
            source = selected if histories is None else train_history[choose.numpy()]
            objective = loss(model(x[source]),y[selected])
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
        model.eval()
        valid = validation if histories is None else validate_history
        with torch.no_grad():
            score = float(loss(torch.cat([model(x[q]) for q in np.array_split(valid,max(1,len(valid)//128))]),y[validation]))
        history.append(score)
        if score < best - 1e-6:
            best, wait = score, 0
            torch.save(model.state_dict(),path)
        else:
            wait += 1
        if epoch % 5 == 0:
            print(path.stem, epoch+1, f"val {score:.5f}", flush=True)
        if wait == 9:
            break
    model.load_state_dict(torch.load(path,weights_only=True))
    model.eval()
    return model, history


def predict_network(model,x,history):
    source = torch.from_numpy(x)
    rows = np.arange(len(source)) if history is None else history
    with torch.no_grad():
        return survey_to_world(np.concatenate([model(source[q]).numpy() for q in np.array_split(rows,max(1,len(rows)//192))]))


def previous_cnn(records):
    old = ROOT/"runs/thermal-faulkner-cnn-v1"
    model = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                          nn.AvgPool2d(2), nn.Flatten(), nn.Linear(256,64),nn.ReLU(),nn.Linear(64,2))
    model.load_state_dict(torch.load(old/"cnn.pt",weights_only=True))
    model.eval()
    pose = calibrate_orientation((records["day1"].frames,records["day1"].thermistor,records["day1"].xy,records["day1"].time))
    predictions = {}
    with torch.no_grad():
        for name in DAY2:
            frames = rig_axes(records[name].frames,*pose)
            result = np.concatenate([model(f).numpy() for f in prior_inputs(frames).split(512)])*2.5+SENSOR_XY
            predictions[name]=result
    return predictions


def errors(xy,pred):
    return np.linalg.norm(xy-pred,axis=-1)


def summarize(name,scope,truth,pred):
    err=errors(truth,pred)
    finite=np.isfinite(err)
    ordered=np.sort(np.where(finite,err,np.inf))
    inverse=lambda q: float(ordered[min(int(np.ceil(q*len(ordered)))-1,len(ordered)-1)])
    decisions=np.full(len(truth),-1,dtype=np.int8)
    decisions[finite]=axis_zone(pred[finite])
    return {"recording":name,"scope":scope,"rows":len(err),"coverage":float(finite.mean()),
            "mean_m":float(err[finite].mean()) if finite.all() else np.inf,
            "median_m":inverse(.5),"p90_m":inverse(.90),"p95_m":inverse(.95),
            "rmse_m":float(np.sqrt(np.mean(err[finite]**2))) if finite.all() else np.inf,
            "within_half_m":float(np.mean(err<=.5)),"within_m":float(np.mean(err<=1)),
            "zone_accuracy":float(np.mean(axis_zone(truth)==decisions))}


def score(predictions, records, split, out):
    result=[]
    for tag, values in predictions.items():
        by_scope={"restricted":[],"all":[],"outside":[]}
        for name, predict in values.items():
            r=records[name]
            samples={"blocked-test":split["test"]} if name=="day1" else {"restricted":r.in_fov,"all":np.ones(len(r.xy),dtype=bool),"outside":~r.in_fov}
            for scope,take in samples.items():
                chosen=(r.xy[take],predict[take])
                result.append({"method":tag,**summarize(name,scope,*chosen)})
                if name in DAY2:
                    by_scope[scope].append(chosen)
        for scope,pairs in by_scope.items():
            if pairs:
                truth,pred=(np.concatenate(x) for x in zip(*pairs,strict=True))
                result.append({"method":tag,**summarize("day2-pooled",scope,truth,pred)})
    for name,r in records.items():
        raw={"truth":r.xy,"time_s":r.time,"csv_index":r.index,"in_fov":r.in_fov}
        for tag, values in predictions.items():
            if name in values:
                raw[tag]=values[name]
        if name=="day1":
            raw.update(split)
        npz_file(out/f"{name}.npz",raw)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=32)
    p.add_argument("--torch-threads",type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    data=recordings(args.dataset)
    split=blocked_split(data["day1"])
    train,validation=(split[key] for key in ("train","validation"))
    end=train[-1]+1
    last_valid=validation[-1]+1
    causal=CausalPreprocess.fit(data["day1"].frames[:end])
    transform={"raw":{name:r.frames.astype(np.float32) for name,r in data.items()},
               "median":{name:paper_preprocess(r.frames,mode="median") for name,r in data.items()},
               "paper":{name:paper_preprocess(r.frames) for name,r in data.items()},
               "causal":{name:causal.apply(r.frames) for name,r in data.items()}}
    effective={name:temporal_indices(r,10) for name,r in data.items()}
    target=local_coords(data["day1"].xy)
    group={}
    losses={}
    with new_stage(args.out) as out:
        for tag, mode, kind in (("WKNN-raw","raw","wknn"),("WKNN-median","median","wknn"),("WKNN-paper","paper","wknn"),
                                 ("Ridge-paper","paper","ridge"),("WKNN-causal","causal","wknn")):
            values=transform[mode]
            model=classical(kind).fit(values["day1"][train].reshape(-1,64),target[train])
            group[tag] = {name: survey_to_world(model.predict(v.reshape(-1,64))) for name,v in values.items() if name != "day1"}
            group[tag]["day1"] = np.full_like(data["day1"].xy,np.nan)
            group[tag]["day1"][split["test"]] = survey_to_world(model.predict(values["day1"][split["test"]].reshape(-1,64)))
            print(tag,flush=True)
        take=split["test"]
        # Reuse the same selected Chebyshev neighbours in the coordinate control.
        # Equal-distance points can otherwise be ordered differently by batch shape.
        distance,index=model.kneighbors(transform["causal"]["day1"][take].reshape(-1,64))
        exact=(distance==0).any(axis=1,keepdims=True)
        weight=np.where(exact,distance==0,1/np.maximum(distance,1e-12))
        weight/=weight.sum(axis=1,keepdims=True)
        world=np.einsum("nk,nkd->nd",weight,data["day1"].xy[train][index])
        sensor=np.einsum("nk,nkd->nd",weight,target[train][index])
        np.testing.assert_allclose(world,survey_to_world(sensor),atol=1e-12)
        for tag,mode,net,windowed in (("CNN-paper","paper",CNN,False),("CNN-causal","causal",CNN,False),
                                      ("CNN-LSTM-causal","causal",CausalCNNLSTM,True)):
            values=transform[mode]
            sequence=effective if windowed else None
            network,losses[tag]=train_network(net,values["day1"],target,split,sequence["day1"] if windowed else None,args.epochs,out/f"{tag}.pt")
            group[tag]={name:predict_network(network,v,sequence[name] if windowed else None) for name,v in values.items()}
            if windowed:
                # Match evaluation cold starts to block boundaries while retaining every requested row.
                adjusted=effective["day1"].copy()
                first=split["test"][0]
                adjusted[first:]=np.maximum(adjusted[first:],first)
                group[tag]["day1"]=predict_network(network,values["day1"],adjusted)
        group["Previous-CNN"]=previous_cnn(data)
        csv_file(out/"metrics.csv",score(group,data,split,out))
        csv_file(out/"recordings.csv",[audit(x) for x in data.values()])
        json_file(out/"published_table_iii.json",REFERENCE)
        json_file(out/"training_trace.json",losses)
        npz_file(out/"causal_transform.npz",{"offset":causal.offset,"scale":np.array(causal.scale)})
        try:
            commit=subprocess.check_output(["git","-C",str(args.dataset),"rev-parse","HEAD"],text=True,stderr=subprocess.DEVNULL).strip()
        except Exception:
            commit="d29ab9ad1eb50ca291fd6fb3345add1cd421f160"
        json_file(out/"manifest.json",{"dataset_commit":commit,"input_hashes":{str(r.path.relative_to(args.dataset)):sha256(r.path) for r in data.values()},
                 "published_doi":"10.1109/JIOT.2022.3161646","fit":"Day 1 light clothing, calibration and model selection on its next contiguous block only",
                 "split":{k:len(v) for k,v in split.items()},"day2_roles":"previously inspected public evidence; S1 is repeated; no RF or occupancy labels",
                 "paper_preprocessing":"four-frame time median (-2,-1,0,+1); SVD rank-one subtraction and scalar min-max fitted separately to the complete unlabeled recording",
                 "causal_preprocessing":"four preceding/current frames; per-frame median and Day-1-training-only spatial median and scale",
                 "source":tree_hash([Path(__file__),Path(__file__).with_name("faulkner_data.py")]),
                 "epochs":args.epochs,"torch_threads":args.torch_threads,"outputs":{p.name:sha256(p) for p in out.iterdir()}})


if __name__=="__main__":
    main()
