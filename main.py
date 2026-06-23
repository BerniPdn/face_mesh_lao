from src.pipeline import run_pipeline

from argparse import ArgumentParser
from dotenv import load_dotenv
import yaml 
import logging
import os


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('-c', '--config', dest='config_filename', required=True)
    parser.add_argument('-l', '--log', type=str, default='./log.log')
    parser.add_argument('-v', '--log_level', type=str, default=logging.INFO, 
                        choices=[logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL])
    args = parser.parse_args()

    with open(args.config_filename, 'r') as stream:
        config = yaml.load(stream, Loader=yaml.Loader)

    # load .env file
    load_dotenv()
    config['base_path'] = os.getenv('BASE_PATH')

    run_pipeline(config, args.log, args.log_level)
