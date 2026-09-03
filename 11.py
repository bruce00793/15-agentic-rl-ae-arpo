from tqdm import tqdm
import os
import requests
import json
import time

"""
    将txt文件分割成多个文件，每个文件10000行
        split -l 10000 -d -a 5 medical_tool_tag.txt data/data_
"""

payload = {}
headers = {
    # 根据cookie把这里换掉
    'cookie': 'jupyterhub-user-secrul.liu-144379277="2|1:0|10:1785929550|36:jupyterhub-user-secrul.liu-144379277|44:YTVlMTdkMjczMWUwNDQ5ZGJlNWVjODU5OTQ0NTY3NTg=|8a6c00cf9d0f3c38a3116955167790ea5eb80da7576e3a126349e7153b77d652"; _xsrf=MnwxOjB8MTA6MTc4Njg4Njg3NXw1Ol94c3JmfDE0ODpZMVZQUVhoaGRIaGFSMUZRVm5ORk1IQlJVVzVXVGxBd1JVTjFkMjFxTVZsaFpGcHFlRWhSUkZoWVNUMDZNbUU0Wm1JMVl6TmxNREJsWTJVNE9HUXdaVEppWW1ZeU5tSTNOemN3Wm1SaFptTTRNVE0yTldVMVltVmtZMlJqTlRNM09EZGxORGt3TkRZMFlqWTBZZz09fDBhNDkzYjE0ZWJhZDBmOTc4NzJmNGNlZTZmNWFlNGI5OWY1MWJjNjNhNGNhZTUwMTQ3MzRiNmYwYTEwNzIwYWY; AIFLOW-SESSION=Yzg4ZTBkMWEtZjlhZS00Y2I2LTg3Y2QtYmEwNmY2Y2UzM2Y1; clientTicket=161248c9-237f-48a3-ac26-5833b37b07b8; timezone=UTC%2B8; locale=zh-Hans; SESSION=MzJiZjllOTAtMmI5MS00OGZhLTg1MDctZTI5ZjkxOWE4NDlj; srefid=CtgQRGpYq0t/TqlUA6K1Ag==; JSESSIONID=2BCC40CD20A6AA3A1BD5D68A1F039791; woodsticket=TTKT-1785907892329-Ayy5u_N5lDP9PxH4h12ACntg-HgcmUCR--overC-prod-us; nezha_user_session=U1QtNTI3OTEwLWNHRmM2TUJxYnJtMzlOLWViQ05OR3RFajA3OHNzb3VzdGVtdQ==; nezha_user=secrul.liu'}

download_path = r'D:\data'
if os.path.exists(download_path) is False:
    os.makedirs(download_path)


"""
    gemini-text
    gemini-image
    gemini-multi-image
    gemini-3-flash-text
    gemini-3-flash-image
    gemini-3-flash-multi-image
    gemini-3-flush-text
    gemini-3-flush-image
    gemini-3-flush-multi-image
"""

num = 4492
# 循环次数和你切分数据个数一致
for i in tqdm(range(0, num), total=num):
    outfile = f'{download_path}/{i}.txt'
    if os.path.exists(outfile):
        continue
    # 根据path把url换掉
    path = f'user/secrul.liu/144379277/api/contents/data2/data_{i:05d}?type=file'
    url = f'https://arch.temu.team/jupyter-api/{path}&_={int(time.time())}'

    # print(i, url)
    # print(url)
    try:
        response = requests.request("GET", url, headers=headers, data=payload, timeout=30)
    except:
        print("请求失败")
        continue
    # print(response.text)
    try:
        result = json.loads(response.text)
        with open(outfile, 'w', encoding='utf-8') as f:
            f.write(result['content'])
    except Exception as e:
        print(i)
        print(e)
        print(response.text)

    # 少sleep一会儿会加快速度，但是不知道会不会出现意外，大家自己衡量
    time.sleep(0.5)