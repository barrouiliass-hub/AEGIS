"""AEGIS reproducible local learning laboratory."""
import argparse
import json


def main():
    parser=argparse.ArgumentParser(description='AEGIS CPU training laboratory')
    sub=parser.add_subparsers(dest='command',required=True)
    d=sub.add_parser('dataset');d.add_argument('--train',type=int,default=48);d.add_argument('--calibration',type=int,default=10)
    d.add_argument('--validation',type=int,default=12);d.add_argument('--test',type=int,default=16);d.add_argument('--output',default='data/wildfire.npz')
    sub.add_parser('prediction-train')
    t=sub.add_parser('rl-train');t.add_argument('--mode',choices=['dqn','predictive'],required=True)
    t.add_argument('--steps',type=int,default=12000);t.add_argument('--seed',type=int,default=71)
    t.add_argument('--interval',type=int,default=4);t.add_argument('--directory');t.add_argument('--resume',action='store_true')
    e=sub.add_parser('evaluate');e.add_argument('--episodes',type=int,default=12)
    sub.add_parser('plots')
    args=parser.parse_args()
    if args.command=='dataset':
        from aegis.prediction.dataset import generate
        generate(args.output,args.train,args.calibration,args.validation,args.test)
    elif args.command=='prediction-train':
        from aegis.prediction.models import train_models
        print(json.dumps(train_models(),indent=2))
    elif args.command=='rl-train':
        from aegis.reinforcement.training import train_policy
        train_policy(args.mode=='predictive',args.steps,args.seed,args.interval,args.directory,args.resume)
    elif args.command=='evaluate':
        from aegis.evaluation.controllers import compare
        compare(range(30000,30000+args.episodes))
    else:
        from aegis.evaluation.plots import generate_plots
        generate_plots()


if __name__=='__main__':main()
