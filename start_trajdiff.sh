docker start trajdiff 2>/dev/null
docker exec -it trajdiff /bin/zsh -c "cd ~/trajdiff && source ../catkin_ws/devel/setup.zsh && python3 trajdiff_node.py"